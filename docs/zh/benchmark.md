# 基准测试

每项任务测试一次。两项 Ideogram 测试在 2026 年 12 月 15 日使用 v0.2.2 运行，其他测试在 2026 年 12 月 11 日使用 Beta 9 运行。README 中的时间和测量方法请看[测试方法](performance.md)。

## 测试条件

- AMD Ryzen AI 9 HX 370，Ubuntu，CPU + NPU 推理，BFP16 权重。
- 每行启动一次工作进程，逐个运行，没有其他 NPU 任务。
- 图像为 1024 × 1024。文生图使用提示词 “A red fox standing in a snowy forest clearing at golden hour.”
- 编辑使用 1024 × 1024 的[参考图](../../assets/gallery/flux2_1.jpg)和提示词 “Change the lighting to warm golden hour. Preserve the subject and composition.” SeedVR2 放大的是同一张图像用 Lanczos 缩小到 256 × 256 后的版本。
- 视频使用提示词 “A small realistic penguin waddles across a snowy beach under a blue sky.” 图生视频从 1216 × 704 的首帧开始。MiniMax-H3 的声音描述为 “Gentle waves and wind.”，不加音乐。
- 步数为各模型的默认值。MOSS 使用 `turbo4` LoRA，MiniMax-H3 使用 LightX2V LoRA，其他行不使用 LoRA。

## 时间的定义

- **推理**：工作进程报告的端到端推理时间，不含工作进程启动和权重加载。
- **各阶段的列**：工作进程日志中每个阶段的时间。阶段总时间等于取整后的单次时间乘以次数，所以相加可能不完全等于推理时间。
- **工作进程总时间**：从启动模型工作进程到它退出的时间，包括加载、推理、保存结果和关闭。
- MiniMax-H3 的推理时间还包括约 1.5 秒未按阶段报告的时间（音频解码和写入 MP4）。

## 文生图

| 模型 | 输出 | **推理（秒）** | 步数 | 种子 | LoRA | 文本编码器（秒） | 视觉编码器（秒） | VAE 编码器（秒） | 去噪（秒） | VAE 解码器（秒） | 工作进程总时间（秒） |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [FLUX.2-klein-4B](../examples/flux2-klein-4B.md) | 1024 × 1024 | **7.66** | 4 | 42 | – | 0.44 | – | – | 6.08 | 1.13 | 17.79 |
| [MOSS-Image-SFT](../examples/moss-image-sft.md) | 1024 × 1024 | **13.03** | 4 | 42 | turbo4 | 0.36 | – | – | 11.36 | 1.31 | 21.75 |
| [Z-Image-Turbo](../examples/z-image-turbo.md) | 1024 × 1024 | **18.46** | 4 | 42 | – | 0.60 | – | – | 16.72 | 1.12 | 34.22 |
| [FLUX.1-schnell](../examples/flux1-schnell.md) | 1024 × 1024 | **18.62** | 4 | 0 | – | 0.86 | – | – | 16.68 | 1.08 | 32.57 |
| [FLUX.3 image klein](../examples/flux3-image-klein.md) | 1024 × 1024 | **29.51** | 16 | 42 | – | 0.77 | – | – | 27.68 | 1.09 | 40.61 |
| [Qwen Image 2.1 Turbo](../examples/qwen-image-2.1-turbo.md) | 1024 × 1024 | **31.87** | 8 | 42 | – | 0.31 | – | – | 29.04 | 2.54 | 41.45 |
| [Krea 2 Turbo](../examples/krea2-turbo.md) | 1024 × 1024 | **44.44** | 8 | 42 | – | 0.22 | – | – | 43.04 | 1.16 | 52.79 |
| [Ideogram 4.6 dev](../examples/ideogram-4.6-dev.md) | 1024 × 1024 | **55.95** | 12 | 42 | – | 0.34 | – | – | 54.24 | 1.42 | 70.86 |

## 编辑和放大

| 模型 | 输出 | **推理（秒）** | 步数 | 种子 | LoRA | 文本编码器（秒） | 视觉编码器（秒） | VAE 编码器（秒） | 去噪（秒） | VAE 解码器（秒） | 工作进程总时间（秒） |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [FLUX.2-klein-4B Edit](../examples/flux2-klein-4B-edit.md) | 1024 × 1024 | **17.24** | 4 | 42 | – | 0.38 | – | 0.89 | 14.84 | 1.14 | 25.32 |
| [Qwen Image 2.1 Turbo Edit](../examples/qwen-image-2.1-turbo-edit.md) | 1024 × 1024 | **43.68** | 8 | 42 | – | 1.62 | 1.46 | 1.88 | 36.16 | 2.59 | 57.07 |
| [FLUX.3 image klein Edit](../examples/flux3-image-klein-edit.md) | 1024 × 1024 | **66.71** | 16 | 42 | – | 0.71 | – | 0.94 | 64.00 | 1.08 | 76.94 |
| [Ideogram 4.6 dev Edit](../examples/ideogram-4.6-dev.md) | 1024 × 1024 | **69.69** | 12 | 42 | – | 0.33 | – | 0.90 | 66.96 | 1.46 | 88.21 |
| [SeedVR2-3B](../examples/seedvr2-3B.md) | 1024 × 1024 | **5.78** | 1 | 0 | – | – | – | 0.86 | 3.51 | 1.40 | 12.80 |

## 视频

| 模型 | 输出 | **推理（秒）** | 步数 | 种子 | LoRA | 文本编码器（秒） | 视觉编码器（秒） | VAE 编码器（秒） | 去噪（秒） | VAE 解码器（秒） | 工作进程总时间（秒） |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [LTX-Video 2B](../examples/ltx-video-2B.md) | 1216 × 704，121 帧，30 fps | **72.02** | 10 | 42 | – | 1.54 | – | – | 50.90 | 19.56 | 74.39 |
| [LTX-Video 2B](../examples/ltx-video-2B.md)（图生视频） | 1216 × 704，121 帧，30 fps | **73.90** | 10 | 42 | – | 1.68 | – | 2.05 | 50.70 | 19.41 | 76.37 |
