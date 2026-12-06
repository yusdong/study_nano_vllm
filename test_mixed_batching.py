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
        history = {}
        production_run = runner.run
        step = 0

        @torch.inference_mode()
        def compare_step(rows, varlen):
            nonlocal step
            step += 1
            sampled = production_run(rows, varlen)
            actual = captured.pop()
            ids = [row.seq_id for row in rows]
            starts = [offsets[i] for i in ids]
            sizes = [row.num_scheduled_tokens for row in rows]
            ends = [s+n for s, n in zip(starts, sizes)]
            tokens = [t for i, s, e in zip(ids, starts, ends) for t in streams[i][s:e]]
            positions = [p for s, e in zip(starts, ends) for p in range(s, e)]
            cu_q = torch.tensor([0, *accumulate(sizes)], dtype=torch.int32, device="cuda")
            cu_k = torch.tensor([0, *accumulate(ends)], dtype=torch.int32, device="cuda")
            # 纯 decode 的 CUDA Graph 可能有补齐行。投影也使用相同的形状。
            padding = 0 if varlen else next(b for b in runner.graph_bs if b >= len(rows)) - len(rows)
            def dense_attention(layer, q, k, v):
                keys, values = [], []
                for req, new_k, new_v in zip(ids, k[:len(tokens)].split(sizes), v[:len(tokens)].split(sizes)):
                    key = (layer, req)
                    if key in history:
                        prev_k, prev_v = history[key]
                        new_k = torch.cat((prev_k, new_k))
                        new_v = torch.cat((prev_v, new_v))
                    history[key] = (new_k, new_v)
                    keys.append(new_k)
                    values.append(new_v)
                out = flash_attn_varlen_func(q[:len(tokens)], torch.cat(keys), torch.cat(values),
                                             cu_q, cu_k, max(sizes), max(ends), causal=True,
                                             softmax_scale=layer.scale)
                if padding:
                    out = torch.cat((out, torch.zeros_like(q[len(tokens):])))
                return out

            with patch.object(Attention, "forward", dense_attention):
                hidden = runner.model(torch.tensor(tokens + [0]*padding, device="cuda"),
                                      torch.tensor(positions + [0]*padding, device="cuda"))
                expected = runner.model.compute_logits(hidden[cu_q[1:]-1]).float().cpu()
            for i, row in enumerate(rows):
                error = ((actual[i]-expected[i]).norm() / expected[i].norm()).item()
                self.assertLess(error, 0.025, f"step={step}, req={ids[i]}, prefill={row.is_prefill}, "
                                f"cached={starts[i]}, q_len={sizes[i]}, batch_q={sizes}, relative_L2={error}")
                offsets[ids[i]] = ends[i]
            return sampled

        counts = dict.fromkeys(streams, 0)
        with patch.object(runner, "run", compare_step):
            while not llm.is_finished():
                outputs, _ = llm.step()
                for output in outputs:
                    counts[output.request_id] += len(output.new_token_ids)
        self.assertGreater(llm.mixed_steps, 0)
        self.assertEqual(counts, dict.fromkeys(streams, params.max_tokens))
        for req, stream in streams.items():
            self.assertEqual(offsets[req], len(stream)-1)


if __name__ == "__main__":
    unittest.main()
