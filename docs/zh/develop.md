# 基于 VigenFlow 开发

VigenFlow 的[模板](../../template/README.md)包含三个模型的完整源代码。你可以用它了解模型如何在 NPU 上运行、修改设计，或加入自己的扩散 Transformer（DiT）模型。模板中的文档目前只有英文版。

| 模型 | 功能 | 各模块说明 |
| --- | --- | --- |
| FLUX.1-schnell | 文生图 | [FLUX.1](../../template/docs/flux1_schnell.md) |
| FLUX.2-klein-4B | 文生图，以及用 1–4 张参考图编辑 | [FLUX.2](../../template/docs/flux2_klein_4B.md) |
| Z-Image-Turbo | 文生图 | [Z-Image](../../template/docs/z_image_turbo.md) |

模板在 Ubuntu 24.04 上运行。VigenFlow 的其他模型以可直接运行的程序提供。

## 源代码包含什么

| 部分 | 作用 |
| --- | --- |
| [模型](../../template/models) | C++ 流水线：文本编码器、去噪器和 VAE |
| [运行时](../../template/runtime) | 创建缓冲区、启动 NPU 程序，并为新的图像尺寸生成指令 |
| [NPU 设计](../../template/npu_designs/README.md) | 用 Python 编写的阵列负责安排核心和搬运数据，C++ 内核在每个核心上运行 |
| [工具](../../template/tools) | 权重下载器、网页服务器和测试 |

NPU 程序可以用 AMD 的开源编译器 Peano 重新构建，不需要 Vitis 许可证。

## 从源代码生成第一张图像

你需要 Ubuntu 24.04、XDNA 2 NPU，以及带开发头文件的 XRT。请按照[快速开始](../../template/README.md#quick-start)操作：安装构建工具、构建程序、下载权重并获取 NPU 程序。

如果只想生成图像，请直接[安装软件包](get-started.md)。它支持更多模型，也不需要构建。

## 加入自己的模型

许多图像和视频模型都由相同的部分组成：矩阵乘法、注意力和 VAE。模板已有这些部分的 NPU 设计，因此你可能不需要编写新的 NPU 代码。

[加入自己的模型](../../template/docs/add_a_model.md)以 Z-Image-Turbo 为例说明每一步：

1. 检查模型是否适合。
2. 复制最接近的模型。
3. 选择矩阵形状并构建 NPU 程序。
4. 转换权重。
5. 编写各个阶段，并逐一与原模型比较。

## 阅读论文

[VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs](https://arxiv.org/abs/2612.45582) 介绍了这些设计及其速度。[与论文的差异](../../template/docs/paper.md)列出论文中每个设计对应的源代码，以及代码中不同的做法。

如果你在研究中使用 VigenFlow，请[引用论文](https://github.com/jia1217/vigenflow#-citation-and-acknowledgement)。

## 参与贡献

欢迎移植模型、加速内核、测试其他 Ryzen AI 处理器或改进文档。提交 Pull Request 之前需要运行的检查见[贡献指南](../../template/CONTRIBUTING.md)。有问题可以在 [Discord](https://discord.gg/87DnMjsccu) 上提问。
