# 测试方法

[模型](models.md)页面的表格列出了各模型的推理时间、模型 ID 和步数。

## 时间的定义

- **推理时间**：运行模型各推理阶段的时间，不含工作进程启动和权重加载。
- **工作进程总时间**：从启动模型工作进程到它退出的时间，包括启动、加载、推理、保存图像和关闭。
- **请求时间**：到服务器完成响应为止的时间，包括工作进程的运行以及请求和响应的处理。

README 统一使用推理时间，它不代表一次完整的服务器请求需要多久。

## 比较条件

README 中的数字在以下条件下测得：AMD Ryzen AI 9 HX 370、Ubuntu、CPU + NPU 推理、BFP16 权重、一张 1024 × 1024 图像。除 MOSS 外，提示词按 512 个文本 token 编码。SeedVR2 不使用提示词。表格中标明了每个模型的步数；Z-Image 的时间按四步计算。MOSS 使用 `turbo4` LoRA，其他时间都不使用 LoRA。每个时间都是 2026 年 12 月 1 日用 Beta 7 运行三次的中间值，测试时没有其他 NPU 任务。MOSS `dmd8` 的时间来自一次运行。

生成和编辑分开列出，因为编辑还要处理输入图像。运行时间会随提示词、参考图和系统设置而变化。各模型的图像质量和功能不同，不应只根据运行时间选择模型。

## 与 AMD Ryzen AI Software 1.8 比较

AMD 的 [Ryzen AI Software 1.8](https://ryzenai.docs.amd.com/en/latest/sd_demo.html) 以预览演示的形式在 NPU 上运行 FLUX.1-schnell 和 FLUX.2-klein-4B。在同一台 Ryzen AI 9 HX 370 上，VigenFlow 支持两倍长的提示词，速度仍然更快，并且能运行 Ryzen AI 1.8 不支持的三个模型：

| 模型 | VigenFlow Beta 7 | Ryzen AI Software 1.8 |
| --- | --- | --- |
| FLUX.1-schnell | 18.2 秒，512 个文本 token | 约 23 秒，256 个文本 token |
| FLUX.2-klein-4B | 7.7 秒，512 个文本 token | 约 10 秒，256 个文本 token |
| FLUX.2-klein-4B Edit | 17.2 秒 | 不支持 |
| Krea 2 Turbo | 42.4 秒 | 不支持 |
| Z-Image-Turbo | 16.8 秒 | 不支持 |

所有时间都是生成一张 1024 × 1024 图像的时间，两项 FLUX 比较都使用 4 步。在我们的测试中，Ryzen AI 1.8 的 FLUX 演示最多接受 256 个文本 token 的提示词。VigenFlow 使用 512 个文本 token，可以容纳更长的提示词。
