"""Fused H3 Q/K RMSNorm + partial split-half RoPE + safe scaling."""
import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_kernel(
    q_ptr, k_ptr, qw_ptr, kw_ptr, tab_ptr, qo_ptr, ko_ptr,
    heads, q_inv, k_inv, eps,
    Q_STRIDE: tl.constexpr, TAB_STRIDE: tl.constexpr,
    D: tl.constexpr, HALF: tl.constexpr, JBLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    token = row // heads
    head = row % heads
    offs = tl.arange(0, D)
    q_base = q_ptr + token * Q_STRIDE + head * D
    k_base = k_ptr + token * Q_STRIDE + head * D

    xq = tl.load(q_base + offs).to(tl.float32)
    xk = tl.load(k_base + offs).to(tl.float32)
    wq = tl.load(qw_ptr + offs).to(tl.float32)
    wk = tl.load(kw_ptr + offs).to(tl.float32)
    nq = tl.rsqrt(tl.sum(xq * xq, axis=0) / D + eps)
    nk = tl.rsqrt(tl.sum(xk * xk, axis=0) / D + eps)
    yq = xq * nq * wq
    yk = xk * nk * wk

    # Split-half partial RoPE on the first 2*HALF dimensions.
    j = tl.arange(0, JBLOCK)
    jmask = j < HALF
    tbase = tab_ptr + token * TAB_STRIDE + j * 4
    c = tl.load(tbase, mask=jmask, other=1.0).to(tl.float32)
    ms = tl.load(tbase + 1, mask=jmask, other=0.0).to(tl.float32)
    s = tl.load(tbase + 2, mask=jmask, other=0.0).to(tl.float32)

    q0 = tl.load(q_base + j, mask=jmask, other=0.0).to(tl.float32) * nq * tl.load(qw_ptr + j, mask=jmask, other=0.0).to(tl.float32)
    q1 = tl.load(q_base + HALF + j, mask=jmask, other=0.0).to(tl.float32) * nq * tl.load(qw_ptr + HALF + j, mask=jmask, other=0.0).to(tl.float32)
    k0 = tl.load(k_base + j, mask=jmask, other=0.0).to(tl.float32) * nk * tl.load(kw_ptr + j, mask=jmask, other=0.0).to(tl.float32)
    k1 = tl.load(k_base + HALF + j, mask=jmask, other=0.0).to(tl.float32) * nk * tl.load(kw_ptr + HALF + j, mask=jmask, other=0.0).to(tl.float32)
    q0r = c * q0 + ms * q1
    q1r = s * q0 + c * q1
    k0r = c * k0 + ms * k1
    k1r = s * k0 + c * k1

    qrow = qo_ptr + row * D
    krow = ko_ptr + row * D
    tail_mask = offs >= 2 * HALF
    tl.store(qrow + offs, (yq * q_inv).to(tl.float16), mask=tail_mask)
    tl.store(krow + offs, (yk * k_inv).to(tl.float16), mask=tail_mask)
    tl.store(qrow + j, (q0r * q_inv).to(tl.float16), mask=jmask)
    tl.store(qrow + HALF + j, (q1r * q_inv).to(tl.float16), mask=jmask)
    tl.store(krow + j, (k0r * k_inv).to(tl.float16), mask=jmask)
    tl.store(krow + HALF + j, (k1r * k_inv).to(tl.float16), mask=jmask)


def fused_qk_norm_rope_scale(q, k, q_weight, k_weight, rope_freqs, eps, q_scale, k_scale):
    """q/k are [n, H*D] strided views; returns contiguous [n,H,D] FP16 q,k."""
    n, hd = q.shape
    d = q_weight.shape[0]
    half = rope_freqs.shape[-3]
    if k.shape != q.shape or d != 128 or half > 64 or 2 * half > d or hd % d:
        raise ValueError("Unsupported fused QK geometry")
    heads = hd // d
    qw = q_weight.contiguous()
    kw = k_weight.contiguous()
    tab = rope_freqs
    if tab.dtype != torch.float32:
        tab = tab.float()
    if q.stride(-1) != 1 or k.stride(-1) != 1 or q.stride(0) != k.stride(0):
        raise ValueError("Unsupported fused QK strides")
    qo = torch.empty((n, heads, d), device=q.device, dtype=torch.float16)
    ko = torch.empty((n, heads, d), device=k.device, dtype=torch.float16)
    _qk_norm_rope_kernel[(n * heads,)](
        q, k, qw, kw, tab, qo, ko,
        heads, 1.0 / float(q_scale), 1.0 / float(k_scale), float(eps),
        Q_STRIDE=q.stride(0), TAB_STRIDE=tab.stride(1),
        D=d, HALF=half, JBLOCK=triton.next_power_of_2(half), num_warps=4,
    )
    return qo, ko
