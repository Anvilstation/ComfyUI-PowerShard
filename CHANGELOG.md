# Changelog / История изменений

## 0.6.1

### Русский

- Исправлено переполнение FP16 в MiniMax H3 с упакованными весами. В режиме FP16 Safe значения остаются в FP32 до защитного масштабирования. Автор [issue #1](https://github.com/Anvilstation/ComfyUI-PowerShard/issues/1#issuecomment-7037182371) подтвердил корректное видео на V100 при 320×320, 22 кадрах и 8 шагах.
- Исправлено падение при обработке H3 MLP по частям с упакованными весами.
- int8 ConvRot: слитное Triton-деквантование и слитная FP16-safe активация/эпилог `QuantLinear`; 1024², 6 шагов — 6.92 → 4.23 c, результат побитово совпадает.
- H3-Image: путь FP16 Safe для DiT (масштабированный FP16 GEMM, построчное масштабирование, FP32 residual/modulation), слитные QK norm+RoPE+scale, смежные RMSNorm+modulation и rotated ConvRot GEMM; 4096², 6 шагов — 86.7 → 43.4 c.

### English

- Fixed FP16 overflow in MiniMax H3 with packed weights. FP16 Safe keeps values in FP32 until scaling. The [reporter](https://github.com/Anvilstation/ComfyUI-PowerShard/issues/1#issuecomment-7037182371) confirmed correct video output on V100 at 320×320, 22 frames and 8 steps.
- Fixed a crash when processing H3 MLPs in chunks with packed weights.

## Unreleased / Не выпущено

### Русский

- int8-линейные слои H3-TE выполняют один GEMM на слой вместо 256 строковых чанков: кодирование 8.33 → 0.91 c на 4×V100.
- int8-веса H3-Image DiT считаются в масштабированном FP16 GEMM, поворот convrot перенесён на активации: 1024², 6 шагов — 18.3 → 10.2 c.
- `/dsh/keep` и освобождение моделей по ролям: резидентные TE/DiT/VAE не выгружаются между запросами.
- H3 fl2va: int8-веса DiT в масштабированном FP16 GEMM (поворот convrot на активациях) и FP16-safe ветка `QuantLinear` идёт по тому же пути; TE можно держать резидентным: видео 960×544/124 кадра/20 шагов — 369.3 → 270.2 c.
- RoPE H3: поворот пар считается поэлементно вместо stack + broadcast-матрицы + cat; видео 960×544 — 270.2 → 228.2 c, результат побитово совпадает.

### English

- int8 H3-TE linears run one GEMM per layer instead of 256-row chunks: encode 8.33 → 0.91 s on 4×V100.
- H3-Image DiT int8 weights run a scaled FP16 GEMM with the convrot rotation moved to the activations: 1024², 6 steps — 18.3 → 10.2 s.
- `/dsh/keep` plus per-role release keeps resident TE/DiT/VAE in memory between prompts.
- H3 fl2va: DiT int8 weights use the scaled FP16 GEMM (convrot rotation on activations), and the FP16-safe `QuantLinear` branch takes the same path, so the TE can stay resident: 960×544, 124 frames, 20 steps — 369.3 → 270.2 s.
- H3 RoPE: the pair rotation is computed elementwise instead of stack + broadcast matmul + cat; 960×544 video — 270.2 → 228.2 s, bit-identical output.
- int8 ConvRot: fused Triton dequantization and fused FP16-safe activation/epilogue in `QuantLinear`; 1024², 6 steps — 6.92 → 4.23 s, bit-identical output.
- H3-Image: FP16-safe DiT path (row-wise scaled FP16 GEMM, FP32 residual/modulation), fused QK norm+RoPE+scale, fused RMSNorm+modulation and rotated ConvRot GEMM; 4096², 6 steps — 86.7 → 43.4 s.


## 0.6.0

### Русский

- Распределённая генерация изображений: SDXL, Flux, Z-Image, Qwen-Image и MOSS-Image. Режим распределения зависит от семейства модели.
- Veda Sparse Attention для MiniMax H3, LoRA, PDD-чекпойнты и Context Windows для H3.
- Общие ноды для LoRA, формата весов и текстовых энкодеров; обновлены отмена генерации и освобождение VRAM.
- В `example_workflows/` — готовые графы для Wan, LTX, MiniMax H3 и image-моделей. Обновлены руководства на русском и английском.

Скачайте `ComfyUI-PowerShard-0.6.0.zip` и распакуйте папку `ComfyUI-PowerShard` в `ComfyUI/custom_nodes`, затем перезапустите ComfyUI. Веса моделей скачиваются отдельно. Пайплайн проверяет CPU-тесты, включая Gloo/Ulysses, и содержимое ZIP. Новые пути для image-моделей и H3 не проверены на CUDA в рамках этого релиза.

### English

- Distributed image generation for SDXL, Flux, Z-Image, Qwen-Image and MOSS-Image. The parallel mode depends on the model family.
- Veda Sparse Attention for MiniMax H3, plus H3 LoRA, PDD checkpoints and Context Windows.
- Shared nodes for LoRA, weight formats and text encoders, with updated cancellation and VRAM cleanup.
- New examples for Wan, LTX, MiniMax H3 and image models in `example_workflows/`, with updated English and Russian guides.

Download `ComfyUI-PowerShard-0.6.0.zip`, extract the `ComfyUI-PowerShard` folder into `ComfyUI/custom_nodes`, and restart ComfyUI. Model weights are downloaded separately. The pipeline runs CPU tests, including Gloo/Ulysses, and verifies the ZIP. This release does not validate the new image and H3 paths on CUDA.
