# 快速上手

本页介绍如何安装 VigenFlow 软件包，并用最快的图像模型 FLUX.2-klein-4B 生成第一张图像。

想用一条命令完成安装？在 Windows 或 Ubuntu 上可以用[一键安装](quick-install.md)，在 Ubuntu 上也可以参考 [Docker 和 Podman 指南](docker.md)。使用 ComfyUI 的话，请看 [VigenFlow 节点](https://github.com/jia1217/ComfyUI-vigenflow)。

## 检查你的电脑

- **处理器**：带 XDNA 2 NPU 并支持 AVX-512 的 AMD Ryzen AI 300 系列。VigenFlow 在 Ryzen AI 9 HX 370 上测试过，其他处理器可能需要不同的 NPU 文件。
- **系统**：Windows x64 或 Ubuntu 24.04 x86_64。
- **磁盘空间**：足够存放[你想用的模型](models.md)，下载过程中最多还需要 10 GB。FLUX.2-klein-4B 为 8.6 GB。

## 安装 NPU 驱动

只需安装一次。

### Windows

从 [AMD 驱动页面](https://www.amd.com/en/support/download/drivers.html)安装 NPU 驱动，然后重启。设备管理器中应出现 **NPU Compute Accelerator Device**。

### Ubuntu

从 [Lemonade PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable) 安装驱动和 XRT，然后重启：

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms libxrt-npu2 libxrt-utils libboost-program-options1.83.0
sudo reboot
```

重启后，`xrt-smi examine` 应能列出 NPU。

## 下载 VigenFlow

下载适合你系统的 v0.2.5 软件包并解压：

**[下载 Windows 版（v0.2.5）](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip)** · **[下载 Ubuntu 版（v0.2.5）](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip)**

已经装有旧版本？请看[升级](upgrading.md)。

## 下载模型并启动 VigenFlow

在解压后的文件夹中打开终端，运行：

::: code-group

```powershell [Windows (PowerShell)]
.\prepare\prepare_base.exe --only flux2_klein_4B
.\start_windows.bat --model flux2-klein-4B
```

```bash [Ubuntu]
prepare/prepare_base.exe --only flux2_klein_4B
./start.sh --model flux2-klein-4B
```

:::

然后在浏览器中打开网页界面 Studio：

| 系统 | 地址 |
| --- | --- |
| Windows | **http://127.0.0.1:11283/** |
| Ubuntu | **http://127.0.0.1:11285/** |

::: tip 用 `--only` 选择模型
从 v0.2.5 开始，不加这个选项时不会下载任何模型。要下载多个模型，请用逗号分隔名称：`--only flux2_klein_4B,z_image_turbo`。每个模型的名称见[模型表格](models.md)。
:::

## 生成图像

1. 选择一个已下载的模型，例如 **flux2-klein-4B**。
2. 输入提示词，然后选择图像尺寸和想用的 LoRA 风格。
3. 点击 **Generate image**。

在终端中按 **Ctrl+C** 可以停止 VigenFlow。

## 把权重放在其他文件夹

默认情况下，权重保存在解压后的 VigenFlow 文件夹旁边的 `all_model_weights` 文件夹中。从 v0.2.5 开始，你可以把权重放在任何位置，例如容量更大的硬盘。打开 `prepare/prepare_models.jsonc`，修改 `weights_root`：

```json
"weights_root": "/data/vigenflow_weights",
```

在 Windows 上，路径请使用 `/`，例如 `"D:/vigenflow_weights"`。下载程序和 VigenFlow 的所有模型都会使用这个文件夹。已有的权重不会自动移动，请自行把模型文件夹移过去。

如果只想在某一次运行时使用其他文件夹，请把它同时传给两个程序。下载程序的选项用下划线，服务器的选项用连字符：

::: code-group

```powershell [Windows (PowerShell)]
.\prepare\prepare_base.exe --only flux2_klein_4B --weights_root D:\vigenflow_weights
.\start_windows.bat --model flux2-klein-4B --weights-root D:\vigenflow_weights
```

```bash [Ubuntu]
prepare/prepare_base.exe --only flux2_klein_4B --weights_root /data/vigenflow_weights
./start.sh --model flux2-klein-4B --weights-root /data/vigenflow_weights
```

:::

## 接下来

- [使用 Studio](studio.md)：编辑、放大、制作视频、添加 LoRA 风格。
- [模型](models.md)：比较大小、速度和许可证。
- [故障排查](troubleshooting.md)：遇到问题时查看。
- [基于 VigenFlow 开发](develop.md)：查看三个模型的源代码，或加入自己的模型。
