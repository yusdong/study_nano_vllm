"""正确性：python -m unittest -v test_fused_decode。微基准：python test_fused_decode.py --bench。"""

import sys
import unittest

import torch
import triton

from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.fused_decode import fused_decode_qkv
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import RotaryEmbedding


def make_case(batch, dtype, dim=128, padding=True):
    # 刻意保留 packed projection 的非紧密行 stride，Q heads 与 KV heads 也不同。
    q_heads, kv_heads = 8, 2
    packed = torch.randn(batch, q_heads + 2*kv_heads, dim, device="cuda", dtype=dtype)
    q, k, v = packed.split([q_heads, kv_heads, kv_heads], dim=1)
    pos = torch.arange(batch, device="cuda") * 7 + 3
    slots = torch.arange(batch, dtype=torch.int32, device="cuda") * 9 + 255
    if padding:
        slots[-1] = -1
    rope = RotaryEmbedding(dim, dim, 1024, 10000).cuda()
    qn, kn = [RMSNorm(dim).to(device="cuda", dtype=dtype) for _ in range(2)]
    with torch.no_grad():
        qn.weight.uniform_(0.5, 1.5)
        kn.weight.uniform_(0.5, 1.5)
    base = torch.full((4, 256, kv_heads, dim), -11, device="cuda", dtype=dtype)
    kc, vc, ref_k, ref_v = [base.clone() for _ in range(4)]

    def reference():
        queries, keys = rope(pos, qn(q), kn(k))
        store_kvcache(keys, v, ref_k, ref_v, slots)
        return queries

    def fused():
        return fused_decode_qkv(q, k, v, pos, qn.weight, kn.weight, rope.cos_sin_cache,
                                kc, vc, slots, qn.eps)

    return reference, fused, (ref_k, ref_v), (kc, vc), slots


class FusedTest(unittest.TestCase):
    @torch.inference_mode()
    def test_reference_and_padding(self):
        torch.manual_seed(42)
        for dtype in (torch.float16, torch.bfloat16):
            for dim in (32, 64, 128, 256):
                with self.subTest(dtype=dtype, dim=dim):
                    ref, fused, expected_cache, actual_cache, slots = make_case(8, dtype, dim)
                    # 两条路径都经过模型 dtype 的舍入，允许规约与 FMA 带来的小误差。
                    tol = 0.04 if dtype == torch.bfloat16 else 0.006
                    torch.testing.assert_close(fused(), ref(), rtol=tol, atol=tol)
                    torch.testing.assert_close(actual_cache[0], expected_cache[0], rtol=tol, atol=tol)
                    torch.testing.assert_close(actual_cache[1], expected_cache[1], rtol=0, atol=0)
                    # 原本分给补齐行的位置必须仍是哨兵值。
                    self.assertTrue((actual_cache[0].flatten(0, 1)[255+9*(len(slots)-1)] == -11).all())


@torch.inference_mode()
def bench():
    # 两条路径先编译再计时，输出稳态算子耗时（不含 attention 和后续层）。
    print("batch   compiled_baseline_us   fused_us")
    for batch in (1, 8, 32):
        ref, fused, *_ = make_case(batch, torch.bfloat16, padding=False)
        ref()
        fused()
        timings = [1000 * triton.testing.do_bench(fn, return_mode="median") for fn in (ref, fused)]
        print(f"{batch:5d}   {timings[0]:20.2f}   {timings[1]:8.2f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        unittest.main()
