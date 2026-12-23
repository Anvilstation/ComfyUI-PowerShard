"""Triton fused INT8 -> FP16 dequantization for ConvRot quantized linears."""
import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def _dequant_i8_fp16_kernel(q_ptr, s_ptr, out_ptr, K, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs = col * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    q = tl.load(q_ptr + row * K + offs, mask=mask, other=0)
    s = tl.load(s_ptr + row)
    tl.store(out_ptr + row * K + offs, (q.to(tl.float32) * s).to(tl.float16), mask=mask)


def dequantize_int8_fp16(qdata: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize row-major INT8 weights to FP16 with per-row FP32 scales."""
    n, k = qdata.shape
    out = torch.empty((n, k), device=qdata.device, dtype=torch.float16)
    _dequant_i8_fp16_kernel[(n, triton.cdiv(k, BLOCK))](
        qdata, scale.reshape(-1), out, k, BLOCK=BLOCK
    )
    return out
