"""SeedVR2 native causal VAE on independent spatial tiles, with host-side FP32 blending."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging


@dataclass(frozen=True)
class SeedVAE:
    path: str
    gpu_ids: tuple
    tile_px: int
    overlap_px: int

    def __post_init__(self):
        if self.tile_px < 64 or not 0 <= self.overlap_px < self.tile_px:
            raise ValueError("SeedVR2 requires tile >= 64 and 0 <= overlap < tile (pixels)")
        if self.tile_px % 8 or self.overlap_px % 8:
            raise ValueError("Use multiples of eight pixels for the SeedVR2 VAE tile and overlap")


def tile_ranges(height, width, tile, overlap):
    stride = tile - overlap
    def spans(length):
        return [(a, min(a + tile, length)) for a in range(0, length, stride)
                if a == 0 or length - a > overlap]
    return [(y, yy, x, xx) for y, yy in spans(height) for x, xx in spans(width)]


def _weights(length, overlap, before, after):
    import torch
    w = torch.ones(length, device="cpu", dtype=torch.float32)
    n = min(overlap, length // 2)
    if n:
        ramp = .5 - .5 * torch.cos(torch.linspace(0, 1, n, device="cpu") * torch.pi)
        if before:
            w[:n] = ramp
        if after:
            w[-n:] = 1 - ramp
    return w


def blend_tiles(data, tiles, runners, encode, overlap_out, progress):
    """Keep at most one result per device, accumulating in native raster order."""
    import torch
    h, w = data.shape[-2:]
    frames = data.shape[-3]
    target_frames = (frames + 3) // 4 if encode else 4 * frames - 3
    out_h, out_w = ((h + 7) // 8, (w + 7) // 8) if encode else (h * 8, w * 8)
    dest = count = None
    with ThreadPoolExecutor(max_workers=len(runners)) as pool:
        for start in range(0, len(tiles), len(runners)):
            progress(0)
            jobs = []
            for run, bounds in zip(runners, tiles[start:start + len(runners)]):
                y, yy, x, xx = bounds
                jobs.append((bounds, pool.submit(run, data[..., y:yy, x:xx])))
            for bounds, future in jobs:
                y, yy, x, xx = bounds
                tile = future.result()[..., :target_frames, :, :].to(device="cpu", dtype=torch.float32)
                if len(tiles) == 1:
                    progress(1)
                    return tile[..., :out_h, :out_w]
                oy, ox = (y // 8, x // 8) if encode else (8 * y, 8 * x)
                tile = tile[..., :out_h-oy, :out_w-ox]
                th, tw = tile.shape[-2:]
                if dest is None:
                    dest = tile.new_zeros((*tile.shape[:-2], out_h, out_w))
                    count = tile.new_zeros((out_h, out_w))
                weight = (_weights(th, overlap_out, y > 0, yy < h)[:, None]
                          * _weights(tw, overlap_out, x > 0, xx < w))
                dest[..., oy:oy+th, ox:ox+tw].addcmul_(tile, weight)
                count[oy:oy+th, ox:ox+tw] += weight
                progress(1)
    return dest.div_(count.clamp_min_(1e-6))


def run_vae(spec, data, encode):
    import torch
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    from comfy.ldm.seedvr.vae import VideoAutoencoderKLWrapper
    from .devices import resolve_gpu_selection

    if encode:
        if data.ndim != 4 or data.shape[-1] < 3:
            raise ValueError("SeedVR2 encode expects RGB video frames [T,H,W,C]")
        data = data[..., :3].permute(3, 0, 1, 2).unsqueeze(0)
    elif data.ndim != 5 or data.shape[1] != 16:
        raise ValueError("SeedVR2 decode expects a [B,16,T,H,W] latent")
    if any(n <= 0 for n in data.shape):
        raise ValueError("SeedVR2 received an empty image, video or latent")
    data = data.detach().to("cpu")
    scale = 1 if encode else 8
    tiles = tile_ranges(*data.shape[-2:], spec.tile_px // scale, spec.overlap_px // scale)
    selected = resolve_gpu_selection(spec.gpu_ids)[:len(tiles)]
    devices = [torch.device("cuda", int(entry["user_id"])) for entry in selected]
    logging.info("PowerShard SeedVR2 VAE %s: %d tiles on %s", "encode" if encode else "decode",
                 len(tiles), [str(device) for device in devices])
    sd, metadata = comfy.utils.load_torch_file(spec.path, safe_load=True, return_metadata=True)
    replicas = []
    try:
        for device in devices:
            with torch.cuda.device(device):
                vae = comfy.sd.VAE(sd=sd, device=device, dtype=torch.float16, metadata=metadata)
            if not isinstance(vae.first_stage_model, VideoAutoencoderKLWrapper):
                raise ValueError("Select the SeedVR2 EMA VAE checkpoint")
            replicas.append(vae)
        del sd
        tile_shape = (*data.shape[:-2], min(data.shape[-2], spec.tile_px // scale),
                      min(data.shape[-1], spec.tile_px // scale))
        estimate = replicas[0].memory_used_encode if encode else replicas[0].memory_used_decode
        mm.load_models_gpu([vae.patcher for vae in replicas], memory_required=estimate(tile_shape, torch.float16),
                           force_full_load=True)
        def runner(vae):
            def run(tile):
                with torch.inference_mode(), torch.cuda.device(vae.device):
                    model = vae.first_stage_model
                    if encode:
                        x = vae.process_input(tile).to(vae.vae_dtype).contiguous()
                        out = model.encode(x, device=vae.device)
                        if out.ndim == 4:
                            out = out.unsqueeze(2)
                    else:
                        z = tile.to(device=vae.device, dtype=vae.vae_dtype).contiguous()
                        out = torch.empty(model.decode_output_shape(z.shape), dtype=z.dtype, device="cpu")
                        model.decode(z, output_buffer=out)
                    return out.to("cpu")
            return run
        bar = comfy.utils.ProgressBar(len(tiles))
        def progress(n):
            mm.throw_exception_if_processing_interrupted()
            if n:
                bar.update(n)
        out = blend_tiles(data, tiles, [runner(v) for v in replicas], encode,
                          spec.overlap_px // 8 if encode else spec.overlap_px, progress)
        vae = replicas[0]
        out = out.to(vae.vae_dtype).to(device=vae.output_device, dtype=vae.vae_output_dtype())
        if encode:
            return vae.format_encoded(out)
        frames = vae.process_output(out).movedim(1, -1)
        return frames.flatten(0, 1)
    finally:
        for vae in replicas:
            mm.unload_model_and_clones(vae.patcher, all_devices=True)
