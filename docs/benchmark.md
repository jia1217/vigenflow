# Benchmark summary

One timed run per model and task with the Beta 9 package, on December 11, 2026. See [performance details](performance.md) for the README times and how we measure them.

## Settings

- AMD Ryzen AI 9 HX 370, Ubuntu, CPU + NPU inference, BFP16 weights, `OMP_NUM_THREADS=12`.
- One worker launch per row, run one at a time with no other NPU jobs.
- Images: 1024 × 1024. Text-to-image rows use the prompt “A red fox standing in a snowy forest clearing at golden hour.”
- Editing rows use the 1024 × 1024 [reference image](../assets/gallery/flux2_1.jpg) and the prompt “Change the lighting to warm golden hour. Preserve the subject and composition.” SeedVR2 upscales the same image resized to 256 × 256 with Lanczos.
- Video rows use the prompt “A small realistic penguin waddles across a snowy beach under a blue sky.” Image-to-video starts from a 1216 × 704 first frame. MiniMax-H3 also gets “Gentle waves and wind.” as its soundscape and no music.
- Steps are each model's defaults. MOSS uses its `turbo4` LoRA and MiniMax-H3 its LightX2V LoRA; the other rows use no LoRA.

## Timing definitions

- **Inference:** the worker's reported end-to-end inference time. It excludes worker startup and weight loading.
- **Stage columns:** each stage's time from the worker's log. Stage totals are the rounded time per iteration multiplied by the number of iterations, so they may not add up exactly to Inference.
- **Worker wall:** from starting the model worker until it exits, including loading, inference, saving the output and shutdown.
- MiniMax-H3 inference also includes about 1.5 s that the worker does not report by stage (audio decoding and MP4 writing).

## Text to image

| Task | Model | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | [FLUX.2-klein-4B](examples/flux2-klein-4B.md) | 1024 × 1024 | – | 4 | 42 | – | 0.44 | – | – | 6.08 | 1.13 | **7.66** | 17.79 |
| Text to image | [MOSS-Image-SFT](examples/moss-image-sft.md) | 1024 × 1024 | – | 4 | 42 | turbo4 | 0.36 | – | – | 11.36 | 1.31 | **13.03** | 21.75 |
| Text to image | [Z-Image-Turbo](examples/z-image-turbo.md) | 1024 × 1024 | – | 4 | 42 | – | 0.60 | – | – | 16.72 | 1.12 | **18.46** | 34.22 |
| Text to image | [FLUX.1-schnell](examples/flux1-schnell.md) | 1024 × 1024 | – | 4 | 0 | – | 0.86 | – | – | 16.68 | 1.08 | **18.62** | 32.57 |
| Text to image | [FLUX.3 image klein](examples/flux3-image-klein.md) | 1024 × 1024 | – | 16 | 42 | – | 0.77 | – | – | 27.68 | 1.09 | **29.51** | 40.61 |
| Text to image | [Qwen Image 2.1 Turbo](examples/qwen-image-2.1-turbo.md) | 1024 × 1024 | – | 8 | 42 | – | 0.31 | – | – | 29.04 | 2.54 | **31.87** | 41.45 |
| Text to image | [Krea 2 Turbo](examples/krea2-turbo.md) | 1024 × 1024 | – | 8 | 42 | – | 0.22 | – | – | 43.04 | 1.16 | **44.44** | 52.79 |

## Editing and upscaling

| Task | Model | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Image editing | [FLUX.2-klein-4B Edit](examples/flux2-klein-4B-edit.md) | 1024 × 1024 | 1024 × 1024 | 4 | 42 | – | 0.38 | – | 0.89 | 14.84 | 1.14 | **17.24** | 25.32 |
| Image editing | [Qwen Image 2.1 Turbo Edit](examples/qwen-image-2.1-turbo-edit.md) | 1024 × 1024 | 1024 × 1024 | 8 | 42 | – | 1.62 | 1.46 | 1.88 | 36.16 | 2.59 | **43.68** | 57.07 |
| Image editing | [FLUX.3 image klein Edit](examples/flux3-image-klein-edit.md) | 1024 × 1024 | 1024 × 1024 | 16 | 42 | – | 0.71 | – | 0.94 | 64.00 | 1.08 | **66.71** | 76.94 |
| Upscaling | [SeedVR2-3B](examples/seedvr2-3B.md) | 1024 × 1024 | 256 × 256 | 1 | 0 | – | – | – | 0.86 | 3.51 | 1.40 | **5.78** | 12.80 |

## Video

| Task | Model | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to video | [LTX-Video 2B](examples/ltx-video-2B.md) | 1216 × 704, 121 frames at 30 fps | – | 10 | 42 | – | 1.54 | – | – | 50.90 | 19.56 | **72.02** | 74.39 |
| Text to video | [MiniMax-H3](examples/minimax-h3.md) | 1024 × 576, 124 frames at 24 fps | – | 4 | 42 | LightX2V (prepacked LoRA) | 12.83 | – | – | 333.64 | 65.75 | **413.77** | 420.27 |
| Image to video | [LTX-Video 2B](examples/ltx-video-2B.md) | 1216 × 704, 121 frames at 30 fps | 1216 × 704 | 10 | 42 | – | 1.68 | – | 2.05 | 50.70 | 19.41 | **73.90** | 76.37 |
| Image to video | [MiniMax-H3](examples/minimax-h3.md) | 1024 × 576, 124 frames at 24 fps | 1216 × 704 | 4 | 42 | LightX2V (prepacked LoRA) | 17.30 | – | 7.98 | 361.04 | 65.90 | **453.73** | 472.16 |
