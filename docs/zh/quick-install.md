# 一键安装

[← 返回 VigenFlow](../../README.md)

**[下载 Windows 版（v0.2.5）](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip)** · **[下载 Ubuntu 版（v0.2.5）](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip)** · **[Docker（Ubuntu）](docker.md)**

使用 ZIP 时，先解压，再按[快速上手](get-started.md#下载模型并启动-vigenflow)操作。也可以使用下面的一键安装。

这是试用 VigenFlow 最快的方法：一条命令完成安装，下载你选择的模型，并启动 VigenFlow 和自带的网页界面。询问模型时，直接按 Enter 会选择最快的 FLUX.2-klein-4B（8 GB）。再次运行同一条命令，可以更新 VigenFlow 或添加模型。

## 🪟 Windows

先安装 [NPU 驱动](get-started.md#安装-npu-驱动)，然后在 PowerShell 中运行：

```powershell
irm https://raw.githubusercontent.com/jia1217/vigenflow/main/install.ps1 | iex
```

安装程序会检查 NPU 驱动，下载最新版本，询问安装文件夹和要下载的模型，然后在单独的窗口中启动 VigenFlow 并打开网页界面。

你也可以选择安装 OpenWebUI。它通过 [uv](https://github.com/astral-sh/uv) 运行，不需要 Docker 或 Python；首次启动会下载约 2 GB，需要几分钟，之后会在浏览器中打开。

如果 Windows 防火墙询问 `vgf-serve.exe`，只在本机使用时，允许或拒绝都可以。电脑重启后，从“开始”菜单的 VigenFlow 文件夹中再次启动 VigenFlow（以及 OpenWebUI，如果已安装）。

## 🐧 Ubuntu（Docker 或 Podman）

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

安装脚本会拉取最新发布的镜像。询问模型时，选择 **13** 安装 Ming-Image 0.2 Design，选择 **14** 安装 Wan2.2 5B。

它会检查 NPU 驱动，缺少时可以帮你安装；如果 Docker 和 Podman 都没有，会安装 Docker；然后询问要下载的模型，并启动 VigenFlow。完成后，打开它显示的地址 **<http://localhost:11283/>**，自带的界面中可以选择图像尺寸和 LoRA 风格。

Docker 安装不再包含 OpenWebUI。如果你用这种方式安装过 Beta 3，运行同一条命令即可更新，权重会保留。[Docker 和 Podman 指南](docker.md)介绍了如何手动完成这些步骤，包括 Podman 和 Docker Compose 的用法。

如果想使用发布的软件包，请看[手动安装指南（英文）](../installation.md)。
