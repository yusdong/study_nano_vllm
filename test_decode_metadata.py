"""在 AutoDL 运行 python -m unittest -v test_decode_metadata。无需模型权重。"""

import unittest
import torch

from nanovllm.engine.decode_metadata import DecodeMetadata
from nanovllm.engine.sequence import Sequence


class MetadataTest(unittest.TestCase):
    def test_row_reuse_and_graph_padding(self):
        for mode in ("staged", "incremental"):
            with self.subTest(mode=mode):
                buf = {name: torch.zeros(4, dtype=dtype, device="cuda") for name, dtype in
                       (("input_ids", torch.long), ("positions", torch.long),
                        ("slot_mapping", torch.int32), ("context_lens", torch.int32))}
                buf["block_tables"] = torch.zeros((4, 3), dtype=torch.int32, device="cuda")
                meta = DecodeMetadata(buf, 256, mode)
                a, b = Sequence([5] * 256), Sequence([9, 4])
                a.block_table, b.block_table = [7], [2]
                a.temperature, b.temperature = 0.5, 1.25

                def check(seqs):
                    temperatures = meta.prepare(seqs, 4)
                    self.assertEqual(temperatures.tolist(), [s.temperature for s in seqs])
                    # 拷回 CPU 等待本轮 H2D 完成，再复用同一块 pinned buffer。
                    self.assertEqual(buf["input_ids"][:len(seqs)].tolist(), [s.last_token for s in seqs])
                    self.assertEqual(buf["positions"][:len(seqs)].tolist(), [len(s)-1 for s in seqs])
                    self.assertEqual(buf["context_lens"].tolist(), [len(s) for s in seqs] + [0]*(4-len(seqs)))
                    slots = [s.block_table[-1]*256 + (len(s)-1) % 256 for s in seqs]
                    self.assertEqual(buf["slot_mapping"].tolist(), slots + [-1]*(4-len(seqs)))
                    for row, seq in enumerate(seqs):
                        self.assertEqual(buf["block_tables"][row, :len(seq.block_table)].tolist(), seq.block_table)

                check([a, b])
                check([a, b])
                self.assertEqual(meta.uploaded_table_rows, 2 if mode == "incremental" else 4)
                a.append_token(10)
                a.block_table.append(3)  # 跨页后，同一对象的长度也能触发刷新。
                check([a, b])
                check([b, a])
                b.block_table = [8]  # 模拟抢占后同一个 seq、相同表长、不同物理页。
                check([b])


if __name__ == "__main__":
    unittest.main()
