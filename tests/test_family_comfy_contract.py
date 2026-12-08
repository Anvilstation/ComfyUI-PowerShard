"""Numerical integration with native ComfyUI blocks, without model downloads."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


def _native_worker(rank, comfy_path, rendezvous):
    import torch.distributed as dist
    sys.path.insert(0, comfy_path)
    sys.argv = ["powershard", "--cpu", "--disable-dynamic-vram", "--use-pytorch-cross-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.ops
    from comfy.ldm.flux3.model import Flux3
    from comfy.ldm.minimax.model import MiniMaxH3ImageModel
    from powershard.image_parallel import ParallelContext, install, run_parallel

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=Path(rendezvous).as_uri())
    try:
        torch.manual_seed(71)
        settings = dict(dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast)
        flux = Flux3(hidden_size=128, num_heads=1, depth=1, depth_single_blocks=1, flow_map=True, **settings)
        image = MiniMaxH3ImageModel(hidden_size=32, num_layers=1, token_refiner_num_layers=1,
                                    num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=64,
                                    latents_dim=4, text_dim=16, time_embed_dim=8, adaln_curve_grid=5,
                                    rope_inv_freq_len=2, pdd_steps=2, pdd_sigmas=[1., .5, 0.], **settings)
        cases = [
            (flux, "flux3", torch.randn(1, 128, 3, 5), torch.tensor([.8]),
             dict(context=torch.randn(1, 3, 20480), ref_latents=[torch.randn(1, 128, 2, 2)])),
            (image, "minimax_h3_image", torch.randn(1, 4, 1, 6, 10), torch.tensor([500.]),
             dict(context=torch.randn(1, 3, 16))),
        ]
        with torch.no_grad():
            for model, family, x, timestep, cond in cases:
                # The worker freezes parameters before FSDP wrapping. Native H3
                # checks the norm weights as well as Q/K for in-place RoPE.
                model.eval().requires_grad_(False)
                for param in model.parameters():
                    param.normal_(0, .04)
                for buf in model.buffers():
                    if buf.is_floating_point():
                        buf.fill_(.25)
                sigmas = torch.tensor([1., .8, .5, 0.])
                expected = model(x.clone(), timestep, **cond, transformer_options={"sample_sigmas": sigmas})
                ctx = ParallelContext(2, rank)
                ctx.min_tokens = 1
                assert family in install(model, ctx)
                actual, stats = run_parallel(model, ctx, "sequence", x, (x, timestep),
                                             dict(cond, transformer_options={"sample_sigmas": sigmas}))
                assert stats["mode"] == "sequence" and stats["attention_calls"] > 0
                assert torch.isfinite(expected).all() and expected.abs().max() > 0
                torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_native_family_models(request, tmp_path):
    comfy_path = request.config.getoption("--comfy")
    if not comfy_path:
        pytest.skip("requires ComfyUI with FLUX.3 and MiniMax H3 Image")
    torch.multiprocessing.spawn(_native_worker, (str(Path(comfy_path).resolve()), str(tmp_path / "store")), nprocs=2)
