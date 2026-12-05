"""单卡 CUDA Graph 的可复用 host 输入与按行更新的页表。"""

import torch


class DecodeMetadata:
    def __init__(self, graph_vars, block_size, mode):
        self.device = dict(graph_vars)
        self.device["temperatures"] = torch.empty_like(graph_vars["input_ids"], dtype=torch.float32)
        self.block_size = block_size
        self.mode = mode
        # graph 使用固定地址的 GPU tensor。host 只在初始化时分配 pinned memory，
        # numpy 视图共享其存储，CPU 填字段时不会逐个创建 PyTorch 标量。
        self.host = {
            name: torch.empty_like(self.device[name], device="cpu", pin_memory=True)
            for name in ("input_ids", "positions", "context_lens", "slot_mapping", "block_tables", "temperatures")
        }
        self.arrays = {name: buf.numpy() for name, buf in self.host.items()}
        self.arrays["block_tables"].fill(0)
        rows = graph_vars["input_ids"].numel()
        self.owners = [None] * rows
        self.lengths = [0] * rows
        self.steps = 0
        self.uploaded_table_rows = 0
        self.table_copies = 0

    def prepare(self, seqs, bucket):
        """只由单卡同步 engine 调用，上一轮采样的 tolist 已等待 H2D 和 replay 完成。"""
        arrays = self.arrays
        size = len(seqs)
        first_dirty = None
        for row, seq in enumerate(seqs):
            length = len(seq)
            table = seq.block_table
            arrays["input_ids"][row] = seq.last_token
            arrays["positions"][row] = length - 1
            arrays["temperatures"][row] = seq.temperature
            arrays["context_lens"][row] = length
            arrays["slot_mapping"][row] = table[-1] * self.block_size + (length - 1) % self.block_size

            # 同一个表在两次分配之间只会 append。换行、抢占重分配、跨页
            # 都会触发刷新；持有对象引用也避免了 Python id 被复用的问题。
            dirty = (self.mode == "staged" or self.owners[row] is not table
                     or self.lengths[row] != len(table))
            if dirty:
                arrays["block_tables"][row, :len(table)] = table
                self.owners[row] = table
                self.lengths[row] = len(table)
                if first_dirty is None:
                    first_dirty = row
            elif first_dirty is not None:
                self.upload_rows(first_dirty, row)
                first_dirty = None
        if first_dirty is not None:
            self.upload_rows(first_dirty, size)

        # 固定图可能大于实际 batch。无效行必须有合法的位置和 token，
        # context_lens=0、slot=-1 使其不会看历史或覆盖真实请求的缓存。
        for name, padding in (("input_ids", 0), ("positions", 0), ("context_lens", 0), ("slot_mapping", -1)):
            arrays[name][size:bucket] = padding
            self.device[name][:bucket].copy_(self.host[name][:bucket], non_blocking=True)
        self.steps += 1
        self.device["temperatures"][:size].copy_(self.host["temperatures"][:size], non_blocking=True)
        return self.device["temperatures"][:size]

    def upload_rows(self, start, end):
        # 连续的脏行合并为一次传输，未使用的尾列由 context_lens 屏蔽。
        self.device["block_tables"][start:end].copy_(self.host["block_tables"][start:end], non_blocking=True)
        self.uploaded_table_rows += end - start
        self.table_copies += 1
