"""Внутренний контракт: Q BLHD, K/V BLHD; mask broadcast в B,H,Lq,Lk.

True в bool mask означает разрешённую связь. По умолчанию causal upper-left,
как SDPA. Возврат return_attn_probs: (output, logsumexp, probabilities после dropout).
Никакого автоматического определения layout по размерам.
"""
from dataclasses import dataclass
import math
import warnings
import torch
from torch.nn import functional as F


class UnsupportedAttention(RuntimeError):
    """Предсказуемое отсутствие семантики ДО вызова CUDA kernel, не CUDA error."""


@dataclass(frozen=True)
class AttentionOptions:
    softmax_scale: float | None = None
    mask: object = None
    causal: bool = False
    causal_alignment: str = "upper_left"
    dropout_p: float = 0.0
    window_size: tuple = (-1, -1)
    alibi_slopes: object = None
    deterministic: bool = False
    return_attn_probs: bool = False
    layout: str = "BLHD"


def validate(q, k, v, o):
    if o.layout != "BLHD" or any(x.ndim != 4 for x in (q,k,v)):
        raise ValueError("Явный layout BLHD требует четыре оси Q/K/V")
    b,lq,hq,d = q.shape
    bk,lk,hk,dk = k.shape
    bv,lv,hv,dv = v.shape
    if b != bk or b != bv or lk != lv or hk != hv or d != dk or not min(b,hq,hk,d,dv,lk) or hq % hk:
        raise ValueError("Несовместимые Q/K/V: batch, K/V length, heads, Q/K dim или GQA")
    if len({x.device for x in (q,k,v)}) != 1 or len({x.dtype for x in (q,k,v)}) != 1 or not q.is_floating_point():
        raise ValueError("Q/K/V должны иметь одинаковый floating dtype и device")
    if not 0 <= o.dropout_p < 1 or o.causal_alignment not in ("upper_left", "bottom_right"):
        raise ValueError("Некорректные dropout или causal_alignment")
    if len(o.window_size) != 2 or any(not isinstance(x,int) or x < -1 for x in o.window_size):
        raise ValueError("window_size: два целых >= -1")
    if o.softmax_scale is not None and not math.isfinite(o.softmax_scale):
        raise ValueError("softmax_scale должен быть конечным")
    if o.mask is not None:
        if o.mask.device != q.device or o.mask.dtype != torch.bool and not o.mask.is_floating_point():
            raise ValueError("mask: bool/floating на том же device")
        if torch.broadcast_shapes(o.mask.shape,(b,hq,lq,lk)) != (b,hq,lq,lk):
            raise ValueError("mask не broadcastable к B,H,Lq,Lk")
    if o.alibi_slopes is not None:
        if o.alibi_slopes.shape not in ((hq,), (b,hq)) or o.alibi_slopes.device != q.device:
            raise ValueError("ALiBi slopes: [Hq] или [B,Hq] на том же device")
    return b,lq,hq,d,lk,hk,dv


def expand_kv(q,k,v):
    repeats = q.shape[2] // k.shape[2]
    return (k.repeat_interleave(repeats,2),v.repeat_interleave(repeats,2)) if repeats != 1 else (k,v)


def bias_tile(q,k,o,a,b,c,d):
    lq,lk = q.shape[1],k.shape[1]
    offset = lk-lq if o.causal_alignment == "bottom_right" else 0
    i = torch.arange(a,b,device=q.device)[:,None]+offset
    j = torch.arange(c,d,device=q.device)[None,:]
    bias = torch.zeros((b-a,d-c),device=q.device,dtype=torch.float32)
    if o.causal:
        bias.masked_fill_(j>i,-torch.inf)
    left,right = o.window_size
    if left >= 0: bias.masked_fill_(j<i-left,-torch.inf)
    if right >= 0: bias.masked_fill_(j>i+right,-torch.inf)
    if o.alibi_slopes is not None:
        slopes = o.alibi_slopes.float()
        if slopes.ndim == 1: slopes = slopes[None]
        bias = bias - slopes[...,None,None]*(i-j).abs()
    if o.mask is not None:
        mask = torch.broadcast_to(o.mask,(q.shape[0],q.shape[2],lq,lk))[...,a:b,c:d]
        bias = bias + (torch.zeros_like(mask,dtype=torch.float32).masked_fill(~mask,-torch.inf) if mask.dtype==torch.bool else mask.float())
    return bias


def math_attention(q,k,v,o,query_chunk=128,key_chunk=512,compute_fp16=False):
    b,lq,h,d,lk,_,dv = validate(q,k,v,o)
    k,v = expand_kv(q,k,v)
    qh,kh,vh = (x.transpose(1,2) for x in (q,k,v))
    scale = d**-.5 if o.softmax_scale is None else o.softmax_scale
    output = torch.empty((b,h,lq,dv),device=q.device,dtype=q.dtype)
    lse = torch.empty((b,h,lq),device=q.device,dtype=torch.float32) if o.return_attn_probs else None
    if o.return_attn_probs and b*h*lq*lk*4 > 512*2**20:
        warnings.warn("return_attn_probs требует большой B*H*Lq*Lk tensor; обычный math использует tiles")
    probs = torch.empty((b,h,lq,lk),device=q.device,dtype=torch.float32) if o.return_attn_probs else None
    from .fp16_safe import scaled_matmul
    mm = scaled_matmul if compute_fp16 else lambda x,y: x.float() @ y.float()
    for a in range(0,lq,query_chunk):
        z = min(a+query_chunk,lq)
        qs = qh[...,a:z,:]
        m = torch.full((b,h,z-a,1),-torch.inf,device=q.device)
        den = torch.zeros_like(m)
        acc = torch.zeros((b,h,z-a,dv),device=q.device)
        for c in range(0,lk,key_chunk):
            e = min(c+key_chunk,lk)
            scores = mm(qs,kh[...,c:e,:].transpose(-1,-2))*scale + bias_tile(q,k,o,a,z,c,e)
            new_m = torch.maximum(m,scores.amax(-1,keepdim=True))
            # Только fully masked rows имеют нулевой результат. NaN не скрывается.
            safe_m = torch.where(new_m == -torch.inf,0.,new_m)
            alpha = torch.exp(m-safe_m)
            p = torch.exp(scores-safe_m)
            pd = F.dropout(p,p=o.dropout_p,training=True) if o.dropout_p else p
            acc = acc*alpha + mm(pd,vh[...,c:e,:])
            den = den*alpha+p.sum(-1,keepdim=True)
            m = new_m
        output[...,a:z,:] = acc/torch.where(den==0,1.,den)
        if probs is not None:
            # Диагностический контракт: одна полная строка softmax, один dropout.
            scores = mm(qs,kh.transpose(-1,-2))*scale+bias_tile(q,k,o,a,z,0,lk)
            logsum = torch.logsumexp(scores,-1,keepdim=True)
            p = torch.exp(scores-torch.where(logsum == -torch.inf,0.,logsum))
            p = F.dropout(p,p=o.dropout_p,training=True) if o.dropout_p else p
            output[...,a:z,:] = mm(p,vh)
            probs[...,a:z,:],lse[...,a:z] = p,logsum.squeeze(-1)
    output = output.transpose(1,2).contiguous()
    return (output,lse,probs) if o.return_attn_probs else output


def sdpa_attention(q,k,v,o):
    validate(q,k,v,o)
    if o.return_attn_probs:
        raise UnsupportedAttention("SDPA не возвращает probabilities/LSE")
    if o.deterministic:
        raise UnsupportedAttention("SDPA automatic dispatch не гарантирует deterministic kernel; используйте math")
    if o.window_size != (-1,-1) or o.alibi_slopes is not None or (o.causal and o.causal_alignment != "upper_left") or (o.causal and o.mask is not None):
        raise UnsupportedAttention("Составной mask/window/ALiBi требует tiled math без большой dense mask")
    k,v = expand_kv(q,k,v)
    # floating mask обязан совпадать по dtype с Q: SDPA-ядро отвергает
    # смешанный dtype ("invalid dtype for bias"); bool-маски валидны как есть.
    mask = o.mask
    if mask is not None and mask.is_floating_point() and mask.dtype != q.dtype:
        mask = mask.to(q.dtype)
    args = dict(attn_mask=mask,dropout_p=o.dropout_p,is_causal=o.causal)
    if o.softmax_scale is not None: args["scale"] = o.softmax_scale
    # Никакого принудительного FLASH_ATTENTION-only context.
    # V100 mem-efficient FMHA prefers contiguous BHLD operands (~4% faster
    # than strided BLHD views on the H3 16MP attention shape).
    qh = q.transpose(1,2)
    kh = k.transpose(1,2)
    vh = v.transpose(1,2)
    if not qh.is_contiguous(): qh = qh.contiguous()
    if not kh.is_contiguous(): kh = kh.contiguous()
    if not vh.is_contiguous(): vh = vh.contiguous()
    return F.scaled_dot_product_attention(qh,kh,vh,**args).transpose(1,2).contiguous()
