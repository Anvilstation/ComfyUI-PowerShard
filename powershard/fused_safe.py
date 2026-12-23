"""Triton activation scaling and output epilogue for the FP16-safe linear path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_absmax_sa_kernel(x_ptr, sa_ptr, bound_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * K
    mx = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, K, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + base + offs, mask=offs < K, other=0.0)
        mx = tl.maximum(mx, tl.abs(v))
    ma = tl.max(mx, axis=0)
    bound = tl.load(bound_ptr)
    ratio = tl.maximum(ma / 16384.0, ma * bound / 16384.0)
    ratio = tl.maximum(ratio, 1.0)
    tl.store(sa_ptr + row, tl.exp2(tl.ceil(tl.log2(ratio))))


@triton.jit
def _scale_cast2_kernel(x_ptr, sa_ptr, out_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    sa = tl.load(sa_ptr + row)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    v = tl.load(x_ptr + row * K + offs, mask=mask, other=0.0)
    tl.store(out_ptr + row * K + offs, (v / sa).to(tl.float16), mask=mask)


@triton.jit
def _epilogue_kernel(
    out_h_ptr,
    sa_ptr,
    bias_ptr,
    out_f_ptr,
    N,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    h = tl.load(out_h_ptr + row * N + offs, mask=mask, other=0.0)
    v = h.to(tl.float32) * tl.load(sa_ptr + row)
    if HAS_BIAS:
        v = v + tl.load(bias_ptr + offs, mask=mask, other=0.0)
    tl.store(out_f_ptr + row * N + offs, v, mask=mask)


def fused_safe_linear(rows, weight, bias, bound):
    """Equivalent to safe_linear(rows, weight, bias, (1.0, bound))."""
    rows = rows.contiguous()
    m, k = rows.shape
    n = weight.shape[0]
    sa = torch.empty((m,), device=rows.device, dtype=torch.float32)
    _row_absmax_sa_kernel[(m,)](rows, sa, bound.reshape(-1)[:1], k, BLOCK=1024)
    ah = torch.empty((m, k), device=rows.device, dtype=torch.float16)
    _scale_cast2_kernel[(m, triton.cdiv(k, 2048))](rows, sa, ah, k, BLOCK=2048)
    out_h = torch.matmul(ah, weight.t())
    out = torch.empty((m, n), device=rows.device, dtype=torch.float32)
    grid = (m, triton.cdiv(n, 1024))
    if bias is None:
        _epilogue_kernel[grid](out_h, sa, out_h, out, n, HAS_BIAS=False, BLOCK=1024)
    else:
        _epilogue_kernel[grid](
            out_h, sa, bias.reshape(-1).contiguous(), out, n, HAS_BIAS=True, BLOCK=1024
        )
    return out
