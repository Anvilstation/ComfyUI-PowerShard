from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch.nn.functional import scaled_dot_product_attention as sdpa
from powershard.image_parallel import ParallelContext, flux3_block, h3_image_block
from powershard.model_family_nodes import PowerShardPikaSigmas
from powershard.native_head_attention import HeadParallelAttention


def _attention(q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    if not skip_reshape:
        q, k, v = [t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2) for t in (q, k, v)]
    if mask is not None and mask.ndim == 3:
        mask = mask.unsqueeze(1)
    out = sdpa(q, k, v, attn_mask=mask)
    return out if skip_output_reshape else out.transpose(1, 2).flatten(2)


@pytest.mark.parametrize("shaped", [False, True])
@pytest.mark.parametrize("return_heads", [False, True])
@pytest.mark.parametrize("mask_rank", [0, 2, 3, 4])
def test_native_head_partition(shaped, return_heads, mask_rank):
    generator = torch.Generator().manual_seed(7)
    q, k, v = [torch.randn(2, 5, n, 4, generator=generator) for n in (7, 9, 9)]
    if not shaped:
        q, k, v = [t.transpose(1, 2).flatten(2) for t in (q, k, v)]
    mask = torch.randn(2, 5, 7, 9, generator=generator)
    mask = {0: None, 2: mask[0, 0], 3: mask[:, 0], 4: mask}[mask_rank]
    kw = dict(mask=mask, skip_reshape=shaped, skip_output_reshape=return_heads)
    split = HeadParallelAttention([torch.device("cpu")] * 3)
    result = split(_attention, q, k, v, 5, **kw)
    torch.testing.assert_close(result, _attention(q, k, v, 5, **kw))


def test_pika_trained_schedule():
    expected = torch.tensor([1., .972973, .923077, .8, .571429, .333333, 0.])
    torch.testing.assert_close(PowerShardPikaSigmas().schedule()[0], expected)


def test_native_buffer_mapping_uses_checkpoint_key_after_prefix_rewrite():
    from powershard.image_backend import map_parameters

    network = torch.nn.Module()
    network.rope = torch.nn.Module()
    network.rope.register_buffer("inv_freq", torch.empty(16))
    network.register_buffer("adaln_t_table", torch.empty(257, 12))
    network.register_buffer("computed", torch.tensor(4), persistent=False)
    source = {"adaln_t_table": torch.empty(257, 12, device="meta"),
              "rope.inv_freq": torch.empty(16, device="meta")}
    identities = {id(v): "model.diffusion_model." + k for k, v in source.items()}
    model = SimpleNamespace(diffusion_model=network, load_model_weights=lambda sd, prefix: network.load_state_dict(sd))
    assert map_parameters(model, source, identities) == {k: identities[id(v)] for k, v in source.items()}
    assert network.rope.inv_freq.is_meta and network.adaln_t_table.is_meta
    assert network.computed.item() == 4


def _sequence_worker(rank, store):
    import torch.distributed as dist
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=Path(store).as_uri())
    try:
        torch.manual_seed(81)
        ctx = ParallelContext(2, rank)
        ctx.min_tokens = 1
        x = torch.randn(1, 11, 8)
        pe = torch.randn(1, 11, 1)

        def flux(x, spans, pe, transformer_options):
            z = x + pe
            override = transformer_options.get("optimized_attention_override")
            y = override(_attention, z, z, z, 2) if override else _attention(z, z, z, 2)
            for a, b, mod in spans:
                x[:, a:b] += y[:, a:b] * mod
            return x

        spans = [(0, 7, .3), (7, 9, .7), (9, 11, .8)]
        expected = flux(x.clone(), spans, pe, {})
        torch.testing.assert_close(flux3_block(flux, ctx, x.clone(), spans, pe, {}), expected)

        def h3(x, t_emb, spans, rope, transformer_options):
            z = (x + rope[0]).reshape(1, -1, 2, 4).transpose(1, 2)
            override = transformer_options.get("optimized_attention_override")
            y = (override(_attention, z, z, z, 2, skip_reshape=True) if override
                 else _attention(z, z, z, 2, skip_reshape=True))
            for a, b, row in spans:
                x[a:b] += y[0, a:b] * t_emb[row]
            return x

        spans = [(0, 2, 1), (2, 4, 0), (4, 11, 2)]
        opts = {"minimax_h3_layout": SimpleNamespace(segments=[(0, 2, "text"), (2, 4, "ref_img"), (4, 11, "video")])}
        t = torch.tensor([.1, .2, .8])
        expected = h3(x[0].clone(), t, spans, pe, opts)
        torch.testing.assert_close(h3_image_block(h3, ctx, x[0].clone(), t, spans, pe, opts), expected)
        assert ctx.stats["attention_calls"] == 2
    finally:
        dist.destroy_process_group()


def test_uneven_sequence_partitions_with_reference_and_text(tmp_path):
    torch.multiprocessing.spawn(_sequence_worker, (str(tmp_path / "rendezvous"),), nprocs=2)
