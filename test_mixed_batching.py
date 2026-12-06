"""python -m unittest -v test_mixed_batching；设置 MODEL 可追加真实模型 logits 对照。"""

import os
import pickle
import unittest
from types import SimpleNamespace
from itertools import accumulate
from unittest.mock import patch

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class MixedBatchTest(unittest.TestCase):
    def test_tensor_parallel_decode_row(self):
        # worker 进程只收到 decode 的 last_token，混合前向也需要知道这一行的类型。
        seq = Sequence([1, 2, 3])
        self.assertTrue(pickle.loads(pickle.dumps(seq)).is_prefill)
        seq.is_prefill = False
        worker = pickle.loads(pickle.dumps(seq))
        self.assertFalse(worker.is_prefill)
        self.assertEqual((worker.token_ids, worker.last_token), ([], 3))

    def test_kv_pressure_preserves_progress(self):
        # 两个请求在同一页边界同时需要新块，KV 池只够一条先完成。
        cfg = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256, eos=-1,
                              kvcache_block_size=256, enable_chunked_prefill=True, enable_prefix_cache=False,
                              enable_mixed_batching=True, num_kvcache_blocks=2)
        scheduler = Scheduler(cfg)
        params = SamplingParams(max_tokens=4, ignore_eos=True)
        a, b = Sequence([1]*254, params), Sequence([2]*255, params)
        scheduler.add(a)
        scheduler.add(b)
        for _ in range(32):
            if scheduler.is_finished():
                break
            rows, varlen = scheduler.schedule()
            self.assertEqual(len(rows), len({s.seq_id for s in rows}))
            scheduler.postprocess(rows, [7]*len(rows), varlen)
        self.assertTrue(scheduler.is_finished())
        self.assertEqual([a.num_completion_tokens, b.num_completion_tokens], [4, 4])
        self.assertGreater(a.metrics.num_preemptions + b.metrics.num_preemptions, 0)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)

    def test_budget_and_partial_output(self):
        cfg = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=4, eos=-1,
                              kvcache_block_size=256, enable_chunked_prefill=True, enable_prefix_cache=True,
                              enable_mixed_batching=True, num_kvcache_blocks=4)
        sched = Scheduler(cfg)
        a, b = Sequence([1]), Sequence([2]*8, SamplingParams(max_tokens=1))
        sched.add(a)
        rows, varlen = sched.schedule()
        sched.postprocess(rows, [7], varlen)
        sched.add(b)
        for expected in (3, 3, 2):
            rows, varlen = sched.schedule()
            self.assertTrue(varlen)
            self.assertEqual(rows, [a, b])
            self.assertEqual([s.num_scheduled_tokens for s in rows], [1, expected])
            # 中间块不发 token，最后一块才生成 b 的第一个 token。
            produced = sched.postprocess(rows, [7, 9], varlen)
            self.assertEqual(produced, [a, b] if expected == 2 else [a])
        self.assertTrue(b.is_finished)
        self.assertEqual(sched.schedule(), ([a], False))

    @unittest.skipUnless(os.environ.get("MODEL"), "设置 MODEL 以测试真实模型")
    def test_mixed_matches_dense_kv_logits(self):
        import torch
        from flash_attn import flash_attn_varlen_func
        from nanovllm import LLM
        from nanovllm.layers.attention import Attention
        from nanovllm.utils.context import reset_context, set_context

        # 固定输出 token 做 teacher forcing，避免随机采样差异在下一步放大。
        llm = LLM(os.environ["MODEL"], max_num_seqs=8, max_num_batched_tokens=128,
                  max_model_len=1024, max_kvcache_blocks=16, enable_prefix_cache=False)
        prompts = [[3]*15, [7]*300, [13]*150]
        params = SamplingParams(max_tokens=5, ignore_eos=True)
        captured = []

        def fixed_token(logits, temperatures):
            captured.append(logits.detach().float().cpu())
            return torch.full((len(temperatures),), 11, device=logits.device, dtype=torch.long)

        llm.model_runner.sampler.forward = fixed_token

        runner = llm.model_runner
        # 参照模型使用相同权重和矩阵形状，但按请求保存连续 KV，不读取被测路径的页表或 slot。
        # 固定的输出 token 让参照侧可以完全独立地还原输入、位置及每步应当选取的 logits。
        streams = {llm.add_request(p, params): p + [11]*params.max_tokens for p in prompts}
        offsets = dict.fromkeys(streams, 0)
        production_run = runner.run
        trace = []

        def record_step(rows, varlen):
            # 先跑完整条生产路径，参照 forward 的编译和缓存写入不会干扰后续生产步。
            ids = [row.seq_id for row in rows]
            sizes = [row.num_scheduled_tokens for row in rows]
            sampled = production_run(rows, varlen)
            # 仅测试时保存本轮新写 KV（按逻辑 token 排列）。若 logits 超限，
            # 同一次运行就能指出第一个偏差明显的层，无需再租卡重跑采集。
            chunks = []
            for row, size in zip(rows, sizes):
                slots = [row.block_table[p // runner.block_size]*runner.block_size + p % runner.block_size
                         for p in range(row.num_cached_tokens, row.num_cached_tokens + size)]
                chunk = runner.kv_cache.flatten(2, 3).index_select(2, torch.tensor(slots, device="cuda"))
                chunks.append(chunk.cpu())
            trace.append((ids, sizes, varlen, captured.pop(), chunks))
            return sampled

        counts = dict.fromkeys(streams, 0)
        with patch.object(runner, "run", record_step):
            while not llm.is_finished():
                outputs, _ = llm.step()
                for output in outputs:
                    counts[output.request_id] += len(output.new_token_ids)
        self.assertGreater(llm.mixed_steps, 0)
        self.assertEqual(counts, dict.fromkeys(streams, params.max_tokens))
        self.assertTrue(any(not varlen and len(ids) == 1 for ids, _, varlen, _, _ in trace))

        # 图捕获了缓存地址。生产请求均已结束且本用例关闭了前缀复用，可清空同一
        # 存储并重新划分连续页；参照侧不会读取生产路径留下的 KV 或生产页表。
        runner.kv_cache.zero_()
        pages = {}
        next_page = 0
        for req, stream in streams.items():
            count = (len(stream) + runner.block_size - 1) // runner.block_size
            pages[req] = list(range(next_page, next_page + count))
            next_page += count
        self.assertLessEqual(next_page, runner.kv_cache.size(2))

        @torch.inference_mode()
        def reference_logits(ids, sizes, varlen):
            starts = [offsets[i] for i in ids]
            ends = [s+n for s, n in zip(starts, sizes)]
            tokens = [t for i, s, e in zip(ids, starts, ends) for t in streams[i][s:e]]
            positions = [p for s, e in zip(starts, ends) for p in range(s, e)]
            input_ids = torch.tensor(tokens, device="cuda")
            pos = torch.tensor(positions, device="cuda")
            if not varlen:
                # 与生产纯 decode 使用同一捕获图和 decode attention；块表、slot、长度
                # 和历史 KV 由参照侧独立生成。此处必须覆盖最后一个请求的单行 decode。
                self.assertEqual(sizes, [1]*len(ids))
                width = max(len(pages[i]) for i in ids)
                tables = [pages[i] + [-1]*(width-len(pages[i])) for i in ids]
                slots = [pages[i][0]*runner.block_size+s for i, s in zip(ids, starts)]
                set_context(False, slot_mapping=torch.tensor(slots, dtype=torch.int32, device="cuda"),
                            context_lens=torch.tensor(ends, dtype=torch.int32, device="cuda"),
                            block_tables=torch.tensor(tables, dtype=torch.int32, device="cuda"))
                try:
                    return runner.run_model(input_ids, pos, False).float().cpu()
                finally:
                    reset_context()

            cu_q = torch.tensor([0, *accumulate(sizes)], dtype=torch.int32, device="cuda")
            cu_k = torch.tensor([0, *accumulate(ends)], dtype=torch.int32, device="cuda")
            def dense_attention(layer, q, k, v):
                keys, values = [], []
                for req, s, e, new_k, new_v in zip(ids, starts, ends, k.split(sizes), v.split(sizes)):
                    start = pages[req][0]*runner.block_size
                    # 独立连续缓存直接按 token 位置写入；无需调用生产的分页写入 kernel。
                    for cache, chunk, parts in ((layer.k_cache, new_k, keys), (layer.v_cache, new_v, values)):
                        flat = cache.flatten(0, 1)
                        flat[start+s:start+e].copy_(chunk)
                        parts.append(flat[start:start+e])
                return flash_attn_varlen_func(q, torch.cat(keys), torch.cat(values), cu_q, cu_k,
                                              max(sizes), max(ends), causal=True, softmax_scale=layer.scale)

            with patch.object(Attention, "forward", dense_attention):
                hidden = runner.model(input_ids, pos)
                return runner.model.compute_logits(hidden[cu_q[1:]-1]).float().cpu()

        for step, (ids, sizes, varlen, actual, chunks) in enumerate(trace, 1):
            expected = reference_logits(ids, sizes, varlen)
            for i, req in enumerate(ids):
                error = ((actual[i]-expected[i]).norm() / expected[i].norm()).item()
                if not error < 0.025:  # 同时捕获 NaN
                    start = pages[req][0]*runner.block_size + offsets[req]
                    ref = runner.kv_cache.flatten(2, 3)[:, :, start:start+sizes[i]].cpu().float()
                    # 每层合并 K/V 和本轮 token 后计算相对 L2。
                    ref = ref.transpose(0, 1).flatten(1)
                    observed = chunks[i].float().transpose(0, 1).flatten(1)
                    layer_errors = (observed-ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)
                    self.fail(f"step={step}, req={req}, varlen={varlen}, cached={offsets[req]}, "
                              f"batch_q={sizes}, logits_relative_L2={error}, limit=0.025, "
                              f"KV_relative_L2_by_layer={[round(v, 5) for v in layer_errors.tolist()]}")
                offsets[req] += sizes[i]
        for req, stream in streams.items():
            self.assertEqual(offsets[req], len(stream)-1)


if __name__ == "__main__":
    unittest.main()
