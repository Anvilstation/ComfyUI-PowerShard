"""Split native SeedVR2 variable-length attention without changing its window packing."""
from types import FunctionType, MethodType, SimpleNamespace

from .image_layout import split_sizes


def distributed_windows(native, ctx, *, q, k, v, heads, cu_seqlens_q, cu_seqlens_k,
                        skip_reshape=False, skip_output_reshape=False, **kwargs):
    from .image_parallel import gather_split

    def call(q, k, v, heads, cq, ck):
        return native(q=q, k=k, v=v, heads=heads, cu_seqlens_q=cq, cu_seqlens_k=ck,
                      skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

    if not ctx.active or ctx.world == 1:
        return call(q, k, v, heads, cu_seqlens_q, cu_seqlens_k)
    if not (skip_reshape and skip_output_reshape):
        raise ValueError("SeedVR2 window parallelism expects packed [tokens, heads, dim] Q/K/V")
    import torch
    q, k, v = (t if isinstance(t, torch.Tensor) else t.take() for t in (q, k, v))
    cq, ck = ([int(x) for x in offsets] for offsets in (cu_seqlens_q, cu_seqlens_k))
    windows = len(cq) - 1
    if len(ck) != len(cq) or cq[-1] != len(q) or ck[-1] != len(k) or len(k) != len(v):
        raise ValueError("Invalid SeedVR2 window offsets")
    if windows >= ctx.world:
        counts = split_sizes(windows, ctx.world)
        cuts = [0]
        for n in counts:
            cuts.append(cuts[-1] + n)
        a, b = cuts[ctx.rank:ctx.rank + 2]
        sizes = [cq[end] - cq[start] for start, end in zip(cuts, cuts[1:])]
        part = call(q[cq[a]:cq[b]], k[ck[a]:ck[b]], v[ck[a]:ck[b]], heads,
                    [x - cq[a] for x in cq[a:b+1]], [x - ck[a] for x in ck[a:b+1]])
        dim = 0
    else:
        # A small image can have just one window. Split its independent heads.
        sizes = split_sizes(heads, ctx.world)
        a = sum(sizes[:ctx.rank])
        b = a + sizes[ctx.rank]
        part = (call(q[:, a:b], k[:, a:b], v[:, a:b], b-a, cq, ck) if b > a
                else q.new_empty((q.shape[0], 0, q.shape[-1])))
        dim = 1
    ctx.stats["attention_calls"] = ctx.stats.get("attention_calls", 0) + 1
    return gather_split(part, SimpleNamespace(world=ctx.world, sizes=sizes, chunk=max(sizes)), dim)


def install_seedvr_windows(network, ctx):
    for block in network.blocks:
        attention = block.attn
        forward = attention.forward.__func__
        if "optimized_var_attention" not in forward.__code__.co_names:
            raise ValueError("This SeedVR2 ComfyUI build lacks the supported packed-window attention interface")
        # Bind a private function namespace to this instance. Native packing, RoPE and
        # output projections stay intact, with no global monkey-patch of ComfyUI.
        namespace = dict(forward.__globals__)
        native = namespace["optimized_var_attention"]
        def sharded(_native=native, **kwargs):
            return distributed_windows(_native, ctx, **kwargs)
        namespace["optimized_var_attention"] = sharded
        bound = FunctionType(forward.__code__, namespace, forward.__name__, forward.__defaults__, forward.__closure__)
        bound.__kwdefaults__ = forward.__kwdefaults__
        attention.forward = MethodType(bound, attention)
        ctx.blocks += 1
