"""Numerical CPU contracts for AC922 configurations. No pretrained weights required."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from powershard.image_parallel import ParallelContext, install, run_parallel
from powershard.seedvr_parallel import distributed_windows
from powershard.seedvr_vae import blend_tiles, tile_ranges


def _restoration_worker(rank, world, comfy_path, store):
    import torch.distributed as dist
    sys.path.insert(0, comfy_path)
    sys.argv = ["powershard", "--cpu", "--disable-dynamic-vram", "--use-pytorch-cross-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.ops
    from comfy.ldm.seedvr.attention import optimized_var_attention
    from comfy.ldm.seedvr.model import NaDiT
    from powershard.native_head_attention import HeadParallelAttention
    from comfy.ldm.modules.attention import attention_pytorch

    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=Path(store).as_uri())
    try:
        with torch.no_grad():
            torch.manual_seed(31)
            ctx = ParallelContext(world, rank)
            ctx.active = True
            for stops in ([0, 5], [0, 2, 4, 9, 12, 14, 21, 24, 27, 30, 33, 39]):
                q, k, v = [torch.randn(stops[-1], 7, 8) for _ in range(3)]
                args = dict(q=q, k=k, v=v, heads=7, cu_seqlens_q=stops, cu_seqlens_k=stops,
                            skip_reshape=True, skip_output_reshape=True)
                expected = optimized_var_attention(**args)
                torch.testing.assert_close(distributed_windows(optimized_var_attention, ctx, **args), expected)
            # Native H3 dense head path with real attention kernel, uneven heads.
            q, k, v = [torch.randn(1, 7, 9, 8) for _ in range(3)]
            args = dict(skip_reshape=True, skip_output_reshape=True)
            h3 = HeadParallelAttention([torch.device("cpu")] * world)
            torch.testing.assert_close(h3(attention_pytorch, q, k, v, 7, **args),
                                       attention_pytorch(q, k, v, 7, **args))

            model = NaDiT(norm_eps=1e-6, num_layers=2, mlp_type="normal", vid_dim=32, txt_in_dim=32,
                          heads=4, head_dim=16, rope_dim=16, expand_ratio=2, device="cpu", dtype=torch.float32,
                          operations=comfy.ops.manual_cast).eval().requires_grad_(False)
            for p in model.parameters():
                p.normal_(0, .04)
            x = torch.randn(1, 16, 1, 10, 14)
            args = (x, torch.tensor([.5]), torch.randn(1, 4, 32))
            kwargs = dict(condition=torch.randn(1, 17, 1, 10, 14), transformer_options={"cond_or_uncond": [0]})
            reference = model(*args, **kwargs)
            ctx = ParallelContext(world, rank)
            assert "seedvr2" in install(model, ctx)
            output, stats = run_parallel(model, ctx, "auto", x, args, kwargs)
            assert stats.get("attention_calls", 0) == (2 if world > 1 else 0)
            assert torch.isfinite(reference).all() and reference.abs().max() > 0
            torch.testing.assert_close(output, reference, rtol=2e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 2, 3, 4, 6])
def test_restoration_ranks(request, tmp_path, world):
    path = request.config.getoption("--comfy")
    if not path:
        pytest.skip("needs native SeedVR2 in ComfyUI")
    # Fork before initializing a group; Linux CPU runners share read-only Torch pages.
    torch.multiprocessing.start_processes(_restoration_worker, (world, str(Path(path).resolve()),
                                          str(tmp_path / "store")), nprocs=world, start_method="fork")


@pytest.mark.parametrize("workers", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("encode", [True, False])
def test_vae_tiles_match_native(request, monkeypatch, workers, encode):
    path = request.config.getoption("--comfy")
    if not path:
        pytest.skip("needs native SeedVR2 VAE tiling in ComfyUI")
    monkeypatch.syspath_prepend(str(Path(path).resolve()))
    monkeypatch.setattr(sys, "argv", ["powershard", "--cpu", "--disable-dynamic-vram"])
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.ldm.seedvr.vae import tiled_vae

    class TinyCodec:
        spatial_downsample_factor = 8
        temporal_downsample_factor = 4

        def encode(self, x):
            pooled = torch.nn.functional.avg_pool3d(x[:, :, ::4], (1, 8, 8)) + x.mean() * .1
            # A causal pass can emit a padded tail; the native tiler crops it.
            return torch.cat((pooled, pooled[:, :, -1:]), dim=2)

        def decode_output_shape(self, shape):
            b, c, t, h, w = shape
            return b, c, 4*t-3, h*8, w*8

        def slicing_decode(self, x, output_buffer):
            return output_buffer.copy_(torch.nn.functional.interpolate(
                x, size=output_buffer.shape[-3:], mode="nearest") + x.mean() * .1)

    model = TinyCodec()
    torch.manual_seed(81)
    data = torch.randn(1, 3, 6, 120, 176) if encode else torch.randn(1, 3, 2, 15, 22)
    tile_px, overlap_px = 64, 16
    reference = tiled_vae(data, model, (tile_px, tile_px), (overlap_px, overlap_px), encode=encode)
    scale = 1 if encode else 8
    tiles = tile_ranges(*data.shape[-2:], tile_px//scale, overlap_px//scale)
    def run(x):
        return model.encode(x) if encode else model.slicing_decode(x, torch.empty(model.decode_output_shape(x.shape)))
    result = blend_tiles(data, tiles, [run]*workers, encode, overlap_px//8 if encode else overlap_px, lambda n: None)
    torch.testing.assert_close(result, reference)
