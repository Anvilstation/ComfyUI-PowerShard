"""Split dense native H3 attention across visible devices, preserving the patched MODEL."""
import logging
from contextlib import nullcontext

import torch

from .image_layout import split_sizes


class HeadParallelAttention:
    def __init__(self, devices):
        self.devices = tuple(devices)
        self.logged = False

    def __call__(self, func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
        native = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
        if (len(self.devices) < 2 or heads < 2 or kwargs.get("enable_gqa")
                or not all(isinstance(t, torch.Tensor) for t in (q, k, v))
                or (mask is not None and (not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3, 4)))):
            return func(q, k, v, heads, **native)

        def as_heads(tensor):
            if skip_reshape:
                return tensor
            batch, tokens, width = tensor.shape
            return tensor.reshape(batch, tokens, heads, width // heads).transpose(1, 2)

        qh, kh, vh = (as_heads(tensor) for tensor in (q, k, v))
        if (any(t.ndim != 4 or t.shape[1] != heads for t in (qh, kh, vh))
                or (mask is not None and mask.ndim == 4 and mask.shape[1] not in (1, heads))):
            return func(q, k, v, heads, **native)

        # Stage all transfers before launching work. Gather only after every
        # device has enqueued its kernel, so no peer waits for the previous result.
        positions = []
        start = 0
        for device, count in zip(self.devices, split_sizes(heads, len(self.devices))):
            if not count:
                break
            stop = start + count
            inputs = tuple(t[:, start:stop].to(device, non_blocking=True).contiguous() for t in (qh, kh, vh))
            local_mask = mask
            if mask is not None:
                if mask.ndim == 4 and mask.shape[1] == heads:
                    local_mask = mask[:, start:stop]
                local_mask = local_mask.to(device, non_blocking=True)
            positions.append((device, count, inputs, local_mask))
            start = stop
        if not self.logged:
            logging.info("PowerShard native H3 dense attention: %s", [(str(d), n) for d, n, _, _ in positions])
            self.logged = True
        parts = []
        for device, count, inputs, local_mask in positions:
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                parts.append(func(*inputs, count, mask=local_mask, attn_precision=attn_precision,
                                  skip_reshape=True, skip_output_reshape=True, **kwargs))
        result = torch.cat([part.to(q.device, non_blocking=True) for part in parts], dim=1)
        if skip_output_reshape:
            return result
        return result.transpose(1, 2).reshape(q.shape[0], qh.shape[2], -1)


def patch_attention(model, gpu_ids):
    from .devices import resolve_gpu_selection
    if hasattr(model, "session"):
        raise ValueError("Use a native H3 MODEL for head parallel attention. PowerShard loaders use their own workers.")
    if model.model.model_config.unet_config.get("image_model") != "minimax_h3":
        raise ValueError("Open-H3 / pi-H3 attention requires a MiniMax H3 video MODEL")
    devices = [torch.device("cuda", int(d["user_id"])) for d in resolve_gpu_selection(gpu_ids)]
    clone = model.clone()
    options = dict(clone.model_options.get("transformer_options", {}))
    previous = options.get("optimized_attention_override")
    if previous is not None and not isinstance(previous, HeadParallelAttention):
        raise ValueError("Remove the existing attention override before enabling PowerShard dense attention")
    options["optimized_attention_override"] = HeadParallelAttention(devices)
    clone.model_options["transformer_options"] = options
    return clone
