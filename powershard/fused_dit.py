"""Fused FP32 RMSNorm + AdaLN modulation for MiniMax H3 DiT blocks."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_mod_kernel(
        x_ptr, w_ptr, shift_ptr, scale_ptr, rows_ptr, out_ptr,
        shift_stride, scale_stride, N: tl.constexpr, eps, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    mod_row = tl.load(rows_ptr + token).to(tl.int64)
    x_row = x_ptr + token * N
    out_row = out_ptr + token * N
    offs = tl.arange(0, BLOCK)

    sum_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, N, BLOCK):
        cols = start + offs
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        sum_sq += x * x
    rstd = tl.rsqrt(tl.sum(sum_sq) / N + eps)

    shift_row = shift_ptr + mod_row * shift_stride
    scale_row = scale_ptr + mod_row * scale_stride
    for start in range(0, N, BLOCK):
        cols = start + offs
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shift = tl.load(shift_row + cols, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_row + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        y = y * w
        y = y * (1.0 + scale) + shift
        tl.store(out_row + cols, y, mask=mask)


def build_mod_rows(segments, total, device):
    rows = torch.empty(total, dtype=torch.int32, device=device)
    pos = 0
    for a, b, row in segments:
        if a != pos or b < a:
            raise ValueError("H3 fused modulation requires contiguous mod segments from row 0")
        if isinstance(row, torch.Tensor):
            rows[a:b] = row.to(device=device, dtype=torch.int32)
        else:
            rows[a:b] = int(row)
        pos = b
    if pos != total:
        raise ValueError(f"H3 fused modulation segment coverage {pos} != {total}")
    return rows


def fused_rmsnorm_modulate(x, weight, eps, shift, scale, mod_rows, block=1024):
    if not x.is_cuda:
        raise ValueError("H3 fused RMSNorm modulation requires a CUDA tensor")
    if x.dtype != torch.float32:
        x = x.float()
    if not x.is_contiguous():
        x = x.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    if shift.stride(-1) != 1:
        shift = shift.contiguous()
    if scale.stride(-1) != 1:
        scale = scale.contiguous()
    if mod_rows.dtype != torch.int32:
        mod_rows = mod_rows.to(torch.int32)
    if not mod_rows.is_contiguous():
        mod_rows = mod_rows.contiguous()
    rows, hidden = x.shape
    out = torch.empty_like(x)
    _rmsnorm_mod_kernel[(rows,)](
        x, weight, shift, scale, mod_rows, out,
        shift.stride(0), scale.stride(0),
        N=hidden, eps=float(eps), BLOCK=block, num_warps=8)
    return out


def _gate_add(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))


def fused_dit_block_forward(self, x, t_emb, mod_segments, rope_freqs,
                            transformer_options=None, attention=None):
    transformer_options = {} if transformer_options is None else transformer_options
    attention = self.attn if attention is None else attention
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    mod_rows = build_mod_rows(mod_segments, x.shape[0], x.device)
    h = fused_rmsnorm_modulate(
        x, self.norm1.weight, self.norm1.eps, shift_msa, scale_msa, mod_rows)
    out = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
    _gate_add(x, gate_msa, out, mod_segments)
    h = fused_rmsnorm_modulate(
        x, self.norm2.weight, self.norm2.eps, shift_mlp, scale_mlp, mod_rows)
    out = self.mlp(h)
    _gate_add(x, gate_mlp, out, mod_segments)
    return x
