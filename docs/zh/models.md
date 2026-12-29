# 模型

在 Studio 或 API 中，用 **ID** 选择模型。表格中每个名称下面就是它的 ID。点击模型名称可以查看示例、设置和基准测试，也可以浏览[示例图库](gallery.md)。

**第一次使用？** 建议从 [FLUX.2-klein-4B](../examples/flux2-klein-4B.md) 开始。它是最快的图像模型，而且同一份 8.6 GB 的下载也能编辑图像。

所有模型都能在 Windows 和 Ubuntu 上运行。MiniMax-H3-Image 需要 v0.2.5 或更高版本，Ming-Image 和 Wan2.2 需要 v0.2.4，Kandinsky ImageSR 需要 v0.2.3，MiniMax-H3 需要 v0.2.1。要下载某个模型，把最后一列的名称传给 `--only`，请看[下载模型](get-started.md#下载模型并启动-vigenflow)。

::: warning 请先查看许可证
有些模型限制商业用途，或限制可以使用的地区。请看[模型许可证](#模型许可证)。
:::

## 文生图

<!-- models:image -->

| 模型和 ID | 下载大小 | 步数 | 时间 | `--only` 名称 |
| --- | ---: | ---: | ---: | --- |
| **[FLUX.1-schnell](../examples/flux1-schnell.md)**<br>`flux1-schnell` | 27 GB | 4 | 18.2 秒 | `flux1_schnell` |
| **[FLUX.2-klein-4B](../examples/flux2-klein-4B.md)**<br>`flux2-klein-4B` | 8.6 GB | 4 | 7.7 秒 | `flux2_klein_4B` |
| **[FLUX.3 image klein](../examples/flux3-image-klein.md)**<br>`flux3-image-klein` | 11.4 GB | 16 | 29.4 秒 | `flux3_image_klein` |
| **[Ideogram 4.6 dev](../examples/ideogram-4.6-dev.md)**<br>`ideogram-4.6-dev` | 19 GiB | 1、4、8 或 12 | 56 秒（12 步） | `ideogram_4_6_dev` |
| **[Krea 2 Turbo](../examples/krea2-turbo.md)**<br>`krea2-turbo` | 20.3 GB | 8 | 42.4 秒 | `krea2_turbo` |
| **[Ming-Image 0.2 Design](../examples/ming-image-0.2.md)**<br>`ming-image-0.2` | 22.5 GB | 12 | 43.6 秒 | `ming_image_0_2` |
| **[MiniMax-H3-Image](../examples/minimax-h3-image.md)**<br>`minimax-h3-image` | 64 GiB，在你的电脑上转换（读取约 93 GB） | 6 | 约 60 秒（2048 × 2048） | `minimax_h3_image` |
| **[MOSS-Image-SFT](../examples/moss-image-sft.md)**<br>`moss-image-sft` | 16 GB + LoRA | 4 | 12.6 秒 | `moss_image_sft` |
| **[Qwen Image 2.1 Turbo](../examples/qwen-image-2.1-turbo.md)**<br>`qwen-image-2.1-turbo` | 19.6 GB | 8 | 30.1 秒 | `qwen_image_2_1_turbo` |
| **[Z-Image-Turbo](../examples/z-image-turbo.md)**<br>`z-image-turbo` | 12 GB | 4 或 8 | 16.8 秒（4 步） | `z_image_turbo` |

<!-- /models:image -->

表中的 MOSS 使用默认的 `turbo4` LoRA。`dmd8` LoRA 使用 8 步，约需 23.6 秒（一次运行）。两者只能选一个，不要同时使用。每个 LoRA 在首次使用时下载 1.2 GB。两个都不用时，MOSS 使用 50 步，约需 4.5 分钟。

Ideogram 默认使用 12 步。它的下载包含 FLUX.2 Klein VAE。

## 编辑和放大

在 Studio 中，在 **Generation** 下选择基础模型，再添加参考图，就可以编辑图像。每个编辑模型与对应的文生图模型共用同一份下载。SeedVR2-3B 的下载为 4.7 GB，Kandinsky ImageSR 2.0 为 5 GB。已有的 API 请求可以继续使用 `-edit` ID。

<!-- models:edit -->

| 模型和 ID | 输入图像 | 步数 | 时间 | `--only` 名称 |
| --- | ---: | ---: | ---: | --- |
| **[FLUX.2-klein-4B Edit](../examples/flux2-klein-4B-edit.md)**<br>`flux2-klein-4B-edit` | 1–4 | 4 | 17.2 秒 | `flux2_klein_4B` |
| **[FLUX.3 image klein Edit](../examples/flux3-image-klein-edit.md)**<br>`flux3-image-klein-edit` | 1–10 | 16 | 65.8 秒 | `flux3_image_klein` |
| **[Ideogram 4.6 dev Edit](../examples/ideogram-4.6-dev.md)**<br>`ideogram-4.6-dev-edit` | 1–10 | 1、4、8 或 12 | 70 秒（12 步） | `ideogram_4_6_dev` |
| **[Ming-Image 0.2 Design Edit](../examples/ming-image-0.2.md#edit-the-poster)**<br>`ming-image-0.2-edit` | 1 | 12 | 93.8 秒 | `ming_image_0_2` |
| **[MiniMax-H3-Image Edit](../examples/minimax-h3-image.md#edit-an-image)**<br>`minimax-h3-image-edit` | 1–2 | 6 | 约 115 秒（2048 × 2048） | `minimax_h3_image` |
| **[Qwen Image 2.1 Turbo Edit](../examples/qwen-image-2.1-turbo-edit.md)**<br>`qwen-image-2.1-turbo-edit` | 1–10 | 8 | 41.6 秒 | `qwen_image_2_1_turbo` |
| **[SeedVR2-3B](../examples/seedvr2-3B.md)**（放大）<br>`seedvr2-3B` | 1 | 1 | 5.3 秒 | `seedvr2` |
| **[Kandinsky ImageSR 2.0](../examples/kandinsky-imagesr-2.0.md)**（放大 ×1、×2、×4）<br>`kandinsky-imagesr-2.0` | 1 | 1 | 5 秒 | `kandinsky_image_sr` |

<!-- /models:edit -->

## 视频

<!-- models:video -->

| 模型和 ID | 任务 | 下载大小 | 步数 | 时间 | `--only` 名称 |
| --- | --- | ---: | ---: | ---: | --- |
| **[LTX-Video 2B](../examples/ltx-video-2B.md)**（0.9.8 蒸馏版）<br>`ltx-video-2B` | 文生视频、图生视频 | 20.0 GB | 10 | 约 72 秒 / 74 秒 | `ltx_video_2B` |
| **[MiniMax-H3](../examples/minimax-h3.md)**（LightX2V 4 步 LoRA）<br>`minimax-h3` | 文生视频或图生视频，带声音 | 约 74 GB，在你的电脑上转换（读取约 93 GB） | 4 | 约 5.5 分钟 | `minimax_h3` |
| **[Wan2.2 5B](../examples/wan2.2-5B.md)**（已合并 4 步 LoRA）<br>`wan2.2-5B` | 文生视频、图生视频 | 14.4 GB | 4 | 约 3 分 40 秒 | `wan2_2_5B` |

<!-- /models:video -->

在 Ubuntu 上，三个视频模型都需要 `ffmpeg` 来保存 MP4。`start.sh` 可以帮你安装。Windows 软件包已包含 MiniMax-H3 处理声音所需的 FFmpeg。

- **LTX-Video**：两个时间分别是文生视频和图生视频，使用默认的 1216 × 704、4 秒、30 fps（121 帧）。768 × 512、2 秒的视频约需 19 秒。
- **MiniMax-H3**：时间是在 Windows 上，从首帧生成 576 × 768、5.17 秒视频（124 帧，24 fps）的时间。在 Ubuntu 上，1024 × 576、5.17 秒的文生视频约需 7 分钟。默认尺寸为 1024 × 576。
- **Wan2.2**：时间对应默认的 1280 × 704、5 秒、24 fps（121 帧）。在 768 × 448 下，2 秒的视频约需 33 秒，5 秒的视频约需 75 秒。视频没有声音。

## 尺寸

图像边长为 16 到 2048 像素，必须是 16 的倍数，以下模型例外：

| 模型 | 限制 |
| --- | --- |
| FLUX.3 | 最小 64 像素 |
| Ideogram | 最小 256 像素；宽高比最大 6:1 |
| MOSS | 最小 256 像素 |
| MiniMax-H3-Image | 512 到 4736 像素，必须是 32 的倍数；最大 16.8 百万像素。适合约 4 百万像素及以上的图像 |
| Ming-Image | 可编辑最大 1.1 百万像素的图像 |
| SeedVR2-3B | 仅支持正方形图像 |
| Kandinsky ImageSR 2.0 | 保持输入图像的宽高比；每边最大 4096 像素 |

视频边长必须是 32 的倍数：

| 模型 | 每边像素 | 时长 |
| --- | --- | --- |
| LTX-Video | 256 到 1280 | 默认 121 帧（4 秒） |
| MiniMax-H3 | 256 到 1024 | 124 到 345 帧（5.17 到 14.38 秒） |
| Wan2.2 | 448 到 1280 | 最多 121 帧（5 秒）；像素数超过 1280 × 704 的尺寸，最长时长略短 |

LTX-Video 和 Wan2.2 会把首帧居中裁剪到视频尺寸。

## 时间是如何测量的

图像时间是在 Ryzen AI 9 HX 370 和 Ubuntu 上生成一张 1024 × 1024 图像的时间，不含模型加载。MiniMax-H3-Image 例外：它的时间是 2048 × 2048 单次运行的时间，包含读取权重的时间，因为它在整个运行过程中都会读取权重。编辑使用一张参考图。Ideogram 的时间来自 v0.2.2，每项任务运行一次；Ming-Image 的时间是 v0.2.4 三次运行的中间值；其他图像时间来自 Beta 7，通常是三次运行的中间值。Windows 上的时间可能不同。

请看[测试方法](performance.md)和[基准测试](benchmark.md)。基准测试是另外单独运行的，所以时间略有不同。

## 模型许可证

模型权重和 LoRA 有各自的许可证。将模型用于商业用途之前，请查看 [MODEL_LICENSES.md](../../MODEL_LICENSES.md)。以下是中文概述，以许可证原文为准。下载程序会要求你接受这七个模型的条款。

- **FLUX.3 image klein**：非商业用途。只有当你和你的关联公司年收入低于 500 万美元时，才可以将生成的图像用于商业用途。请看 [FLUX Kommunity License](https://bfl.ai/licensing)。
- **Ideogram 4.6 dev** 使用 [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)。100 万美元的年收入门槛、关联公司规则以及对商业模型服务的限制，请看第 2 节。
- **Krea 2 Turbo**：有限的商业用途。请看 [Krea 2 Community License](https://www.krea.ai/krea-2-licensing)。
- **Qwen Image 2.1 Turbo**：仅限研究和评估。商业用途需要另外取得许可证。
- **MiniMax-H3**：除非 MiniMax 向你授予许可证，否则在美国、欧盟、英国和韩国没有任何使用权利。在其他地区，须遵守其 Acceptable Use Policy（可接受使用政策），商业产品必须标明“MiniMax H3”，收入超过 2000 万美元时需要 MiniMax 的书面许可。请看 [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)。
- **MiniMax-H3-Image**：除非 MiniMax [向你授予许可证](https://platform.minimax.io/console/license)，否则在美国、欧盟、英国和韩国没有任何使用权利。它的许可证与 MiniMax-H3 的不同。在其他地区，如果你和你的关联公司年收入超过 100 万美元，或要把模型作为托管服务提供给他人，需要 MiniMax 的书面授权。商业产品必须标明“MiniMax-H3-Image”。请看 [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE)。
- **LTX-Video 2B**：年收入达到或超过 1000 万美元的公司，用于商业用途时需要与 Lightricks 另行签订协议。请看 [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt)。

其他模型使用 Apache-2.0 或 MIT 许可证。
