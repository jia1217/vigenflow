# Models

Choose a model by its **ID** in Studio or in the API. The tables show the ID under each name. Click a model name for examples, settings and benchmarks, or browse the [gallery](gallery.md).

**New here?** Start with [FLUX.2-klein-4B](examples/flux2-klein-4B.md). It is the fastest image model, and the same 8.6 GB download also edits images.

All models run on Windows and Ubuntu. MiniMax-H3-Image needs v0.2.5 or later, Ming-Image and Wan2.2 need v0.2.4, Kandinsky ImageSR needs v0.2.3, and MiniMax-H3 needs v0.2.1. To download one, pass the name in the last column to `--only`; see [Download a model](get-started.md#download-a-model-and-start-vigenflow).

::: warning Check the license first
Some models limit commercial use or where you can use them. See [Model licenses](#model-licenses).
:::

## Text to image

<!-- models:image -->

| Model and ID | Download | Steps | Time | Name for `--only` |
| --- | ---: | ---: | ---: | --- |
| **[FLUX.1-schnell](examples/flux1-schnell.md)**<br>`flux1-schnell` | 27 GB | 4 | 18.2 s | `flux1_schnell` |
| **[FLUX.2-klein-4B](examples/flux2-klein-4B.md)**<br>`flux2-klein-4B` | 8.6 GB | 4 | 7.7 s | `flux2_klein_4B` |
| **[FLUX.3 image klein](examples/flux3-image-klein.md)**<br>`flux3-image-klein` | 11.4 GB | 16 | 29.4 s | `flux3_image_klein` |
| **[Ideogram 4.6 dev](examples/ideogram-4.6-dev.md)**<br>`ideogram-4.6-dev` | 19 GiB | 1, 4, 8 or 12 | 56 s (12 steps) | `ideogram_4_6_dev` |
| **[Krea 2 Turbo](examples/krea2-turbo.md)**<br>`krea2-turbo` | 20.3 GB | 8 | 42.4 s | `krea2_turbo` |
| **[Ming-Image 0.2 Design](examples/ming-image-0.2.md)**<br>`ming-image-0.2` | 22.5 GB | 12 | 43.6 s | `ming_image_0_2` |
| **[MiniMax-H3-Image](examples/minimax-h3-image.md)**<br>`minimax-h3-image` | 64 GiB, converted on your PC (reads about 93 GB) | 6 | about 60 s (2048 × 2048) | `minimax_h3_image` |
| **[MOSS-Image-SFT](examples/moss-image-sft.md)**<br>`moss-image-sft` | 16 GB + LoRA | 4 | 12.6 s | `moss_image_sft` |
| **[Qwen Image 2.1 Turbo](examples/qwen-image-2.1-turbo.md)**<br>`qwen-image-2.1-turbo` | 19.6 GB | 8 | 30.1 s | `qwen_image_2_1_turbo` |
| **[Z-Image-Turbo](examples/z-image-turbo.md)**<br>`z-image-turbo` | 12 GB | 4 or 8 | 16.8 s (4 steps) | `z_image_turbo` |

<!-- /models:image -->

MOSS uses its default `turbo4` LoRA here. The `dmd8` LoRA uses 8 steps and takes about 23.6 s (one run). Use one or the other, not both. Each is a 1.2 GB download the first time you use it. Without either LoRA, MOSS uses 50 steps and takes about 4.5 minutes.

Ideogram defaults to 12 steps. Its download includes the FLUX.2 Klein VAE.

## Editing and upscaling

In Studio, select the base model under **Generation** and add a reference image to edit. Each editing model uses the same download as its text-to-image model. SeedVR2-3B is a 4.7 GB download, and Kandinsky ImageSR 2.0 is 5 GB. Existing API requests can keep using the `-edit` IDs.

<!-- models:edit -->

| Model and ID | Input images | Steps | Time | Name for `--only` |
| --- | ---: | ---: | ---: | --- |
| **[FLUX.2-klein-4B Edit](examples/flux2-klein-4B-edit.md)**<br>`flux2-klein-4B-edit` | 1–4 | 4 | 17.2 s | `flux2_klein_4B` |
| **[FLUX.3 image klein Edit](examples/flux3-image-klein-edit.md)**<br>`flux3-image-klein-edit` | 1–10 | 16 | 65.8 s | `flux3_image_klein` |
| **[Ideogram 4.6 dev Edit](examples/ideogram-4.6-dev.md)**<br>`ideogram-4.6-dev-edit` | 1–10 | 1, 4, 8 or 12 | 70 s (12 steps) | `ideogram_4_6_dev` |
| **[Ming-Image 0.2 Design Edit](examples/ming-image-0.2.md#edit-the-poster)**<br>`ming-image-0.2-edit` | 1 | 12 | 93.8 s | `ming_image_0_2` |
| **[MiniMax-H3-Image Edit](examples/minimax-h3-image.md#edit-an-image)**<br>`minimax-h3-image-edit` | 1–2 | 6 | about 115 s (2048 × 2048) | `minimax_h3_image` |
| **[Qwen Image 2.1 Turbo Edit](examples/qwen-image-2.1-turbo-edit.md)**<br>`qwen-image-2.1-turbo-edit` | 1–10 | 8 | 41.6 s | `qwen_image_2_1_turbo` |
| **[SeedVR2-3B](examples/seedvr2-3B.md)** (upscaling)<br>`seedvr2-3B` | 1 | 1 | 5.3 s | `seedvr2` |
| **[Kandinsky ImageSR 2.0](examples/kandinsky-imagesr-2.0.md)** (upscaling ×1, ×2, ×4)<br>`kandinsky-imagesr-2.0` | 1 | 1 | 5 s | `kandinsky_image_sr` |

<!-- /models:edit -->

## Video

<!-- models:video -->

| Model and ID | Tasks | Download | Steps | Time | Name for `--only` |
| --- | --- | ---: | ---: | ---: | --- |
| **[LTX-Video 2B](examples/ltx-video-2B.md)** (0.9.8 distilled)<br>`ltx-video-2B` | Text to video, image to video | 20.0 GB | 10 | about 72 s / 74 s | `ltx_video_2B` |
| **[MiniMax-H3](examples/minimax-h3.md)** (LightX2V 4-step LoRA)<br>`minimax-h3` | Text or image to video, with sound | about 74 GB, converted on your PC (reads about 93 GB) | 4 | about 5.5 min | `minimax_h3` |
| **[Wan2.2 5B](examples/wan2.2-5B.md)** (4-step LoRA merged in)<br>`wan2.2-5B` | Text to video, image to video | 14.4 GB | 4 | about 3 min 40 s | `wan2_2_5B` |

<!-- /models:video -->

On Ubuntu, all three video models need `ffmpeg` to save the MP4. `start.sh` offers to install it. The Windows package includes the FFmpeg that MiniMax-H3 needs for sound.

- **LTX-Video:** times are for text to video / image to video at the default 1216 × 704, 4 s at 30 fps (121 frames). A 768 × 512, 2 s video takes about 19 s.
- **MiniMax-H3:** the time is for a 5.17 s video (124 frames at 24 fps) at 576 × 768 from a first frame, on Windows. On Ubuntu, a 1024 × 576, 5.17 s text-to-video takes about 7 minutes. The default size is 1024 × 576.
- **Wan2.2:** the time is for the default 1280 × 704, 5 s at 24 fps (121 frames). At 768 × 448, a 2 s video takes about 33 s and a 5 s video about 75 s. The videos have no sound.

## Sizes

Image sides run from 16 to 2048 pixels, in multiples of 16, with these exceptions:

| Model | Limits |
| --- | --- |
| FLUX.3 | Starts at 64 pixels |
| Ideogram | Starts at 256 pixels; aspect ratios up to 6:1 |
| MOSS | Starts at 256 pixels |
| MiniMax-H3-Image | 512 to 4736 pixels, in multiples of 32; up to 16.8 megapixels. Made for about 4 megapixels or more |
| Ming-Image | Edits images of up to 1.1 megapixels |
| SeedVR2-3B | Square images only |
| Kandinsky ImageSR 2.0 | Keeps the input's shape; up to 4096 pixels per side |

Video sides are in multiples of 32:

| Model | Pixels per side | Length |
| --- | --- | --- |
| LTX-Video | 256 to 1280 | Default 121 frames (4 s) |
| MiniMax-H3 | 256 to 1024 | 124 to 345 frames (5.17 to 14.38 s) |
| Wan2.2 | 448 to 1280 | Up to 121 frames (5 s); slightly shorter for sizes with more pixels than 1280 × 704 |

LTX-Video and Wan2.2 center-crop a first frame to the video size.

## How the times were measured

Image times cover one 1024 × 1024 image on a Ryzen AI 9 HX 370 with Ubuntu, and leave out model loading. MiniMax-H3-Image is the exception: its times are single runs at 2048 × 2048 and include reading the weights, which it does during the whole run. Edits use one reference image. The Ideogram times are from one v0.2.2 run per task, the Ming-Image times are the middle result of three v0.2.4 runs, and the other image times are from Beta 7, usually the middle result of three runs. Windows times may differ.

See [How we measure](performance.md) and the [benchmark summary](benchmark.md), which has separate runs and so slightly different times.

## Model licenses

Model weights and LoRAs have their own licenses. Check [MODEL_LICENSES.md](../MODEL_LICENSES.md) before using a model commercially. The downloader asks you to accept the terms for these seven models.

- **FLUX.3 image klein:** non-commercial use. You can use generated images commercially only if you and your affiliates have less than USD 5 million in annual revenue. See the [FLUX Kommunity License](https://bfl.ai/licensing).
- **Ideogram 4.6 dev** uses the [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). See section 2 for the US$1 million annual revenue threshold, affiliate rules and restrictions on commercial model services.
- **Krea 2 Turbo:** limited commercial use. See the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing).
- **Qwen Image 2.1 Turbo:** research and evaluation only. Commercial use needs a separate license.
- **MiniMax-H3:** no rights in the United States, the EU, the UK or South Korea unless MiniMax grants you a license. Elsewhere, its Acceptable Use Policy applies, commercial products must show "MiniMax H3", and more than US$20 million in revenue needs MiniMax's written permission. See the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
- **MiniMax-H3-Image:** no rights in the United States, the EU, the UK or South Korea unless MiniMax [grants you a license](https://platform.minimax.io/console/license). This is not the MiniMax-H3 license. Elsewhere, you need MiniMax's written authorization if you and your affiliates have more than US$1 million in yearly revenue, or to offer the model as a hosted service. Commercial products must show "MiniMax-H3-Image". See the [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE).
- **LTX-Video 2B:** companies with US$10 million or more in annual revenue need a separate agreement with Lightricks for commercial use. See the [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt).

The other models use Apache-2.0 or MIT.
