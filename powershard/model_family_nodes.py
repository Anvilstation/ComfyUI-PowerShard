"""ComfyUI nodes for the Klein, MiniMax Image and H3 derivative workflows."""
from pathlib import PurePosixPath

from .config import DistributedConfig

CATEGORY = "PowerShard/FLUX.3 and H3"
CONFIG = ("POWERSHARD_CONFIG",)


def _choices(folder):
    import folder_paths
    return (folder_paths.get_filename_list(folder),)


class PowerShardFamilyImageLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": _choices("diffusion_models")},
                "optional": {"config": CONFIG, "weights": ("POWERSHARD_WEIGHTS",), "lora": ("POWERSHARD_LORA",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, unet_name, config=None, weights=None, lora=None):
        from .image_nodes import PowerShardImageLoader
        return PowerShardImageLoader().load("diffusion_models/" + unet_name, config or DistributedConfig(),
                                            parallel="auto", weights=weights, lora=lora)

    @classmethod
    def IS_CHANGED(cls, unet_name, config=None, weights=None, lora=None):
        from .image_nodes import PowerShardImageLoader
        return PowerShardImageLoader.IS_CHANGED("diffusion_models/" + unet_name, config or DistributedConfig(),
                                                weights=weights, lora=lora)


class PowerShardFamilyEncoder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_name": _choices("text_encoders"), "type": (["flux3", "minimax"],),
                             "device": (["default", "cpu"],)}, "optional": {"config": CONFIG}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, clip_name, type, device="default", config=None):
        from .common_nodes import PowerShardTextEncoder
        placement = {"cpu": "cpu_fp32", "default": "workers"}[device]
        # Native adapter/DWD jobs run on the host. Free the workers after encoding
        # even if no subsequent PowerShard denoiser asks them to release memory.
        return PowerShardTextEncoder().load(clip_name, type, placement, "release_now", config or DistributedConfig())

    @classmethod
    def IS_CHANGED(cls, clip_name, type, device="default", config=None):
        from .common_nodes import PowerShardTextEncoder
        return PowerShardTextEncoder.IS_CHANGED(clip_name, type, device, "release_now", config)


class PowerShardPikaBase:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": _choices("diffusion_models")}}

    RETURN_TYPES = ("POWERSHARD_PIKA_BASE",)
    FUNCTION = "select"
    CATEGORY = CATEGORY

    def select(self, unet_name):
        return (unet_name,)


def _pika_partition(filename):
    name = PurePosixPath(filename.replace("\\", "/")).name.lower()
    return next((part for part in ("fl2va", "ref2va") if part in name), None)


class PowerShardPikaFlexLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("POWERSHARD_PIKA_BASE",), "lora_name": _choices("loras"),
                             "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0})},
                "optional": {"config": CONFIG, "weights": ("POWERSHARD_WEIGHTS",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, model, lora_name, strength_model=1., config=None, weights=None):
        from .common_nodes import PowerShardLoRA
        from .ltx_nodes import PowerShardH3QuantLoader
        base, adapter = _pika_partition(model), _pika_partition(lora_name)
        if base and adapter and base != adapter:
            raise ValueError(f"Pika H3 Flex {adapter} adapter requires an {adapter} checkpoint, got {base}")
        loras = PowerShardLoRA().add(lora_name, strength_model)[0] if strength_model else ()
        return PowerShardH3QuantLoader().load(model, config or DistributedConfig(), weights=weights, lora=loras)

    @classmethod
    def IS_CHANGED(cls, model, lora_name, strength_model=1., config=None, weights=None):
        from .wan_nodes import _stat
        from .web_api import provider_stamp
        return (_stat("diffusion_models", model), _stat("loras", lora_name), strength_model,
                repr(config), repr(weights), provider_stamp())


class PowerShardPikaSigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "schedule"
    CATEGORY = CATEGORY

    def schedule(self):
        import torch
        # Official Pika knots, converted to the video sigmas of the Comfy H3 base (shift 12).
        return (torch.tensor([12 * t / (1 + 11 * t) for t in (1., .75, .5, .25, .1, .04, 0.)],
                             dtype=torch.float32, device="cpu"),)


class PowerShardNativeH3Attention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "gpu_ids": ("STRING", {"default": "all"})},
                "optional": {"config": CONFIG}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = CATEGORY

    def patch(self, model, gpu_ids="all", config=None):
        from .native_head_attention import patch_attention
        return (patch_attention(model, config.gpu_ids if config else gpu_ids),)


class PowerShardSeedVR2Model(PowerShardFamilyImageLoader):
    CATEGORY = "PowerShard/SeedVR2"

    def load(self, unet_name, config=None, weights=None, lora=None):
        from .image_nodes import PowerShardImageLoader
        # Release the denoiser before the VAE phase needs these same GPUs.
        return PowerShardImageLoader().load("diffusion_models/" + unet_name, config or DistributedConfig(),
                                            parallel="sequence", keep_in_memory=False, weights=weights, lora=lora)


class PowerShardSeedVR2VAE:
    CATEGORY = "PowerShard/SeedVR2"
    RETURN_TYPES = ("POWERSHARD_SEED_VAE",)
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": _choices("vae"), "tile_px": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 8}),
                             "overlap_px": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 8})},
                "optional": {"config": CONFIG}}

    def select(self, vae_name, tile_px=512, overlap_px=64, config=None):
        import folder_paths
        from .seedvr_vae import SeedVAE
        path = folder_paths.get_full_path_or_raise("vae", vae_name)
        return (SeedVAE(path, (config or DistributedConfig()).gpu_ids, tile_px, overlap_px),)

    @classmethod
    def IS_CHANGED(cls, vae_name, tile_px=512, overlap_px=64, config=None):
        from .wan_nodes import _stat
        return (_stat("vae", vae_name), tile_px, overlap_px, repr(config))


class PowerShardSeedVR2Encode:
    CATEGORY = "PowerShard/SeedVR2"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pixels": ("IMAGE",), "vae": ("POWERSHARD_SEED_VAE",)}}

    def encode(self, pixels, vae):
        from .seedvr_vae import run_vae
        return ({"samples": run_vae(vae, pixels, True)},)


class PowerShardSeedVR2Decode:
    CATEGORY = "PowerShard/SeedVR2"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("POWERSHARD_SEED_VAE",)}}

    def decode(self, samples, vae):
        from .seedvr_vae import run_vae
        return (run_vae(vae, samples["samples"], False),)


FAMILY_NODES = {cls.__name__: cls for cls in (
    PowerShardFamilyImageLoader, PowerShardFamilyEncoder, PowerShardPikaBase, PowerShardPikaFlexLoader,
    PowerShardPikaSigmas, PowerShardNativeH3Attention, PowerShardSeedVR2Model, PowerShardSeedVR2VAE,
    PowerShardSeedVR2Encode, PowerShardSeedVR2Decode)}
FAMILY_NAMES = {
    "PowerShardFamilyImageLoader": "PowerShard: FLUX.3 Klein / MiniMax H3 Image",
    "PowerShardFamilyEncoder": "PowerShard: FLUX.3 / H3 Conditioning Encoder",
    "PowerShardPikaBase": "PowerShard: Pika H3 Flex Base Checkpoint",
    "PowerShardPikaFlexLoader": "PowerShard: Pika H3 Flex Adapter + Loader",
    "PowerShardPikaSigmas": "PowerShard: Pika H3 Flex Six-Step Sigmas",
    "PowerShardNativeH3Attention": "PowerShard: Open-H3 / pi-H3 Dense Attention",
    "PowerShardSeedVR2Model": "PowerShard: SeedVR2 DiT",
    "PowerShardSeedVR2VAE": "PowerShard: SeedVR2 Spatial VAE",
    "PowerShardSeedVR2Encode": "PowerShard: SeedVR2 VAE Encode",
    "PowerShardSeedVR2Decode": "PowerShard: SeedVR2 VAE Decode",
}
