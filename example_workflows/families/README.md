# FLUX.3 Klein, H3 and SeedVR2 workflows

Open a JSON file in ComfyUI, select your installed weights and supply the input image or video shown in the graph. Use a ComfyUI build that contains the native nodes used in the example. The source graphs were compared with [ComfyUI d26f67f](https://github.com/Comfy-Org/ComfyUI/tree/d26f67f3b9b4dc05fab19ad385b17d2c2886303c).

| Family | Included workflows | What runs on multiple GPUs |
| --- | --- | --- |
| FLUX.3 Image Klein | Base and distilled, each with text-to-image and reference editing, bounding-box layout and prompt upsampling | FSDP denoiser weights. Target-image tokens in early image blocks and joint blocks split across ranks. Reference and text preprocessing use the native model. |
| MiniMax H3 Image | Text-to-image, reference editing and character swap | FSDP denoiser weights. Each rank computes its target-image rows with global attention over text, references and the target. The image model uses its own PDD sigma grid and image VAE. |
| Pika H3 Flex | Text-to-video, first/last-frame conditioning and reference-to-video with audio | The H3 FSDP loader merges the matching Flex adapter into its shards and uses H3 sequence parallelism. The sigma node supplies the six trained intervals. |
| Open-H3 Regenerate 2K | FL2VA refinement of an existing draft video | The native H3 model and refiner keep their LoRA, Sharp curves, latent upscaler and decoder. Dense attention splits heads over the selected GPUs within each step. |
| Open-H3 Regenerate 2K IC | Ref2VA enhancement of an existing video, retaining the draft soundtrack | The draft feeds both the reference conditioning and the latent upscaler. PowerShard distributes the encoder weights and the dense attention heads. ComfyUI places the refiner weights and runs the H3 VAEs. |
| SeedVR2 3B | Video restoration and image upscaling | The native DiT uses FSDP weights. Ranks process whole attention windows, or split heads for a small input. Each active GPU runs its own native VAE replica on different spatial tiles. |
| pi-H3 1.5 | Standard VAE and DWD workflows, each with 2-step and 4-step adapter selection | The same dense head split runs inside the native video model. LakonLab handles the adapter, scheduler and final-step pixel prediction for DWD. |

### Setup and GPU selection

#### AC922: SeedVR2 and Open-H3 IC

Use the **PowerShard Config** node in each graph. The SeedVR2 graph exposes the selection inside its upscale subgraph. These IDs refer to the current process's CUDA-visible order. Noncontiguous IDs and GPU UUIDs also work.

| GPUs | Example `gpu_ids` | Coverage |
| --- | --- | --- |
| 1 | `0` | Primary, single-device reference |
| 2 | `0,1` | Primary |
| 3 | `0,1,2` | Primary, uneven partitions |
| 4 | `0,1,2,3` | Primary |
| 6 | `0,1,2,3,4,5` | Additional six-card AC922 configuration |

- **SeedVR2**. Open `seedvr2_3b_image.json` or `seedvr2_3b_video.json`. Put `seedvr2_3b_int8_convrot.safetensors` in `models/diffusion_models` and `seedvr2_ema_vae_fp16.safetensors` in `models/vae`. The native fixed conditioning comes from the DiT checkpoint. The VAE defaults to 512-pixel tiles with 64 pixels of overlap. Each tile retains the entire time axis and uses the native causal cache. The CPU blends overlapping results in FP32. Inputs with fewer tiles than selected GPUs use fewer VAE replicas. Tile size and overlap affect the result, so keep both fixed for GPU-count comparisons. [Comfy-Org weights](https://huggingface.co/Comfy-Org/SeedVR2)
- **Open-H3 2K IC**. Open `open_h3_regenerate_2k_ic.json` and select the draft video. Install the IC nodes and the LynnReal fast H3 VAE loader used by this workflow. Select the Ref2VA base, H3 encoder and VAEs, the 3D latent upscaler and the three ComfyUI adapters (HyperFlow, LMS Sharp and IC). The default schedule is `up3`. The fast decoder's compiler is off by default. [Extension and file layout](https://github.com/slmonker/ComfyUI-OpenH3Regenerate2KIC) · [Converted IC adapter](https://huggingface.co/slmonker/Open-H3-Regenerate-2K-IC-ComfyUI)
- **Проверка на AC922.** Используйте один короткий исходный ролик, одинаковый seed, разрешение и тайлы. Сравните результат при 1, 2, 3 и 4 GPU, затем при 6. Для SeedVR2 проверьте границы тайлов, число кадров и пики VRAM отдельно для VAE и денойзера. Для IC проверьте лица, размеры кадра и синхронность исходной звуковой дорожки. Время подготовки моделей учитывайте отдельно от генерации.

- For image workflows, select a single-file ComfyUI diffusion checkpoint, the listed conditioning encoder and the matching VAE. Source checkpoints can be quantized. The image loaders use `dequantize` storage policy. MiniMax H3 Image keeps its FSDP groups in FP32 to preserve its high-precision projections and output heads. Connect **PowerShard Config** with CPU weight placement when the shards exceed aggregate VRAM. [Klein weights](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) · [H3 Image weights](https://huggingface.co/Comfy-Org/MiniMax-H3-Image)
- For Pika, select the FL2VA base and adapter for text or first/last-frame generation. Select both Ref2VA files for multimodal reference generation. The original video and audio VAEs are separate. [Pika model and adapter files](https://huggingface.co/Pika-Labs/Pika-H3-Flex)
- Open-H3 requires the **ComfyUI-Open-H3-Regenerate** extension and its refiner weights. Choose the installed paths in the graph, including the curve table, and select your draft video. This workflow uses the original FL2VA recipe. [Extension](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate) · [Model](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)
- pi-H3 requires **ComfyUI-piFlow** and the 1.5 adapter matching the selected step count and decoder. Connect the DWD decoder only with a DWD adapter. Audio uses the H3 audio VAE in both workflows. [LakonLab setup and weights](https://github.com/Lakonik/ComfyUI-piFlow/blob/main/docs/piH3.md)
- The family conditioning encoder uses the native tokenizer and shards encoder weights over the configured workers. It releases the worker session after encoding. Prompt enhancers use their own native loader and generation node. Their language-model weights and VAE weights are separate from the denoiser shards.
- The default GPU selection is `all`. Connect a **PowerShard Config** to the image, Pika or conditioning loader to select a subset. For Open-H3 and pi-H3 set `gpu_ids` on **Dense H3 Attention** (for example `0,2`). Their denoiser weights use ComfyUI's native placement and offload. These example graphs replace upstream Sol sparse attention with dense attention. The first dense dispatch logs participating devices and head counts. Interconnect bandwidth, token count and attention backend affect speed.

### Проверка на сервере

Откройте нужный JSON, выберите свои файлы моделей и входные медиа. Для первичной проверки задайте одинаковые seed, промпт и разрешение в двух запусках с одним и несколькими GPU. Для изображений проверьте также редактирование с референсом. Для Pika и pi-H3 проверьте длительность и звук, для Regenerate — размер результата. В DWD-графе кадры выдаёт узел DWD Decode.

### Workflow sources

The JSON files are adaptations of the revisions below. Each file records its exact source in `extra.powershard.source`. Changes cover PowerShard model and conditioning loaders, Pika adapter wiring and sigma generation, and dense head parallelism in the two native-extension pipelines. Upstream licenses and notices are in [licenses](licenses/).

- [Comfy-Org workflow templates](https://github.com/Comfy-Org/workflow_templates/tree/16779bd76e7247f0875feb9776d079aef3d3e598)
- [Lakonik pi-H3 workflows](https://github.com/Lakonik/ComfyUI-piFlow/tree/f259c78d494b16536626617104383ec0d88c0960/workflows)
- [Open-H3 Regenerate examples](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate/tree/46ff77854417ed6d6f99d10ee4430faa7e9e72bf/example_workflows)
