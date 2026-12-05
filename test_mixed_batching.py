"""python -m unittest -v test_mixed_batching；设置 MODEL 可追加真实模型 logits 对照。"""

import os
import pickle
import unittest
from types import SimpleNamespace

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
    def test_mixed_matches_individual_logits(self):
        import torch
        from nanovllm import LLM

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

        def drain():
            result = {}
            while not llm.is_finished():
                # step 输出省略中间块，但 sampler 的 logits 仍按调度行排列。
                scheduled = []
                original = llm.scheduler.schedule
                def record():
                    rows, varlen = original()
                    scheduled.extend(s.seq_id for s in rows)
                    return rows, varlen
                llm.scheduler.schedule = record
                try:
                    outputs, _ = llm.step()
                finally:
                    llm.scheduler.schedule = original
                logits = captured.pop()
                for out in outputs:
                    result.setdefault(out.request_id, []).append(logits[scheduled.index(out.request_id)])
            return result

        reference = []
        for prompt in prompts:
            req = llm.add_request(prompt, params)
            reference.append(drain()[req])
        ids = [llm.add_request(p, params) for p in prompts]
        actual = drain()
        self.assertGreater(llm.mixed_steps, 0)
        for req, expected in zip(ids, reference):
            self.assertEqual(len(actual[req]), len(expected))
            for x, y in zip(actual[req], expected):
                # varlen 和专用 decode kernel 的浮点规约顺序不同，比较相对 RMS 误差。
                self.assertLess((x-y).norm().item() / y.norm().item(), 0.025)


if __name__ == "__main__":
    unittest.main()
