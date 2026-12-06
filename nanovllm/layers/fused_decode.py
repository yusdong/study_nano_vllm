"""Qwen3 decode 中融合逐 head RMSNorm、半向量 RoPE 和 KV 分页写入。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_qkv(Q, K, V, POS, Q_WEIGHT, K_WEIGHT, TRIG, KC, VC, SLOTS, OUT,
               Q_STRIDE: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
               Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
               EPS: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    # Triton 3.1 要求 arange 的上界在编译期可知。
    half: tl.constexpr = DIM // 2
    i = tl.arange(0, half)
    # 一个 program 负责一个 head，GQA 的 Q head 和 KV head 数可以不同。
    if head < Q_HEADS:
        base = Q + token * Q_STRIDE + head * DIM
        weight = Q_WEIGHT
    else:
        base = K + token * K_STRIDE + (head - Q_HEADS) * DIM
        weight = K_WEIGHT
    left = tl.load(base + i).to(tl.float32)
    right = tl.load(base + half + i).to(tl.float32)
    scale = tl.rsqrt(tl.sum(left * left + right * right, axis=0) / DIM + EPS)
    # 对齐基线的精度边界：RMS 用 FP32 累加，再按模型 dtype 乘权重，然后做 RoPE。
    dtype: tl.constexpr = Q.dtype.element_ty
    left = ((left * scale).to(dtype) * tl.load(weight + i)).to(dtype).to(tl.float32)
    right = ((right * scale).to(dtype) * tl.load(weight + half + i)).to(dtype).to(tl.float32)
    pos = tl.load(POS + token)
    cos = tl.load(TRIG + pos * DIM + i).to(tl.float32)
    sin = tl.load(TRIG + pos * DIM + half + i).to(tl.float32)
    lo = left * cos - right * sin
    hi = right * cos + left * sin
    if head < Q_HEADS:
        out = OUT + (token * Q_HEADS + head) * DIM
        tl.store(out + i, lo)
        tl.store(out + half + i, hi)
    else:
        # graph 补齐行也计算 Q，但 slot=-1 的行绝不能修改真实 KV。
        slot = tl.load(SLOTS + token)
        if slot >= 0:
            kv_head = head - Q_HEADS
            offset = (slot.to(tl.int64) * KV_HEADS + kv_head) * DIM
            tl.store(KC + offset + i, lo)
            tl.store(KC + offset + half + i, hi)
            source = V + token * V_STRIDE + kv_head * DIM
            tl.store(VC + offset + i, tl.load(source + i))
            tl.store(VC + offset + half + i, tl.load(source + half + i))


def fused_decode_qkv(q, k, v, positions, q_weight, k_weight, trig, k_cache, v_cache, slots, eps):
    """输入是同一个 QKV 投影的切片，行 stride 通常大于单个切片宽度。"""
    tokens, q_heads, dim = q.shape
    out = torch.empty((tokens, q_heads, dim), device=q.device, dtype=q.dtype)
    _fused_qkv[(tokens, q_heads + k.size(1))](
        q, k, v, positions, q_weight, k_weight, trig, k_cache, v_cache, slots, out,
        q.stride(0), k.stride(0), v.stride(0), q_heads, k.size(1), dim, eps,
    )
    return out
