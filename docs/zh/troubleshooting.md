# 故障排查

在表中找到你看到的消息或问题。如果这里没有解决办法，请[报告问题](#报告问题)。

| 你看到的情况 | 查看 |
| --- | --- |
| 不确定 NPU 是否正常 | [检查 NPU](#检查-npu) |
| `run.exe failed with exit code 134` | [退出代码 134](#所有模型都报退出代码-134) |
| `Illegal instruction` 或退出代码 132 | [退出代码 132](#illegal-instruction或退出代码-132) |
| `Cannot allocate memory` 或 buffer object 错误 | [锁定内存](#ubuntu-上出现-cannot-allocate-memory) |
| Studio 打不开 | [地址和端口](#studio-打不开) |
| 出现 `no model selected`，或下载程序下载了太多模型 | [指定模型](#下载程序不下载或下载了太多模型) |
| `The weights of ... are not installed` | [权重文件夹](#提示权重未安装) |
| LoRA 风格无法下载 | [LoRA 下载](#lora-风格无法下载) |
| Ubuntu 上没有保存视频 | [ffmpeg](#ubuntu-上没有保存视频) |
| 生成图像后内存仍被占用 | [释放内存](#生成图像后内存仍被占用) |
| Docker 或 Podman 的消息 | [Docker 和 Podman](#docker-和-podman) |

## 检查 NPU

**Windows**：打开设备管理器，查找 **NPU Compute Accelerator Device**。如果没有，请[安装驱动](get-started.md#安装-npu-驱动)并重启。

**Ubuntu**：运行下面两条命令。第一条应列出设备，第二条应列出 NPU。

```bash
ls -l /dev/accel/accel0
xrt-smi examine
```

如果其中一条失败，请[安装驱动](get-started.md#安装-npu-驱动)并重启。

## 所有模型都报退出代码 134

在 Ubuntu 上，`vgf-serve` 输出 `run.exe failed with exit code 134`，同时 `sudo dmesg` 中有类似这样的内容：

```text
Message callback ret -22
Channel in bad state
```

**原因**：某些 Linux 内核自带的 AMD XDNA 驱动会拒绝 XRT 2.25 发给 NPU 的消息。有用户在内核 `7.0.0-38` 上报告过这个问题。

**解决办法**：从 Lemonade PPA 安装驱动并重启。`amdxdna-dkms` 软件包会为你的内核编译驱动，系统会加载它来代替自带的驱动：

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms
sudo reboot
```

**检查**：`modinfo -n amdxdna` 输出的路径应包含 `updates/dkms`，`xrt-smi examine` 应能列出 NPU。

使用 Docker 或 Podman 时，请在主机上操作，而不是在容器里。

## Illegal instruction，或退出代码 132

模型工作进程需要支持 AVX-512 的处理器，例如 Ryzen AI 300 系列。请看[检查你的电脑](get-started.md#检查你的电脑)。

## Ubuntu 上出现 Cannot allocate memory

如果错误提到分配 buffer object，或出现 `Cannot allocate memory`，说明锁定内存的上限太低。

- **Ubuntu 软件包或无 root 的 Podman**：运行 `ulimit -l`。如果输出的数字很小，例如 8192，请在 `/etc/security/limits.d/` 中提高上限，然后重新登录。
- **Docker**：在 `docker run` 命令中加上 `--ulimit memlock=-1:-1`。

## Studio 打不开

检查 VigenFlow 是否仍在终端中运行，以及端口是否正确：

| 安装方式 | 地址 |
| --- | --- |
| Windows 软件包 | http://127.0.0.1:11283/ |
| Ubuntu 软件包 | http://127.0.0.1:11285/ |
| Docker 或 Podman | http://localhost:11283/ |

要使用其他端口，请看[提示词、保存图像和端口](studio.md#提示词保存图像和端口)。

## 下载程序不下载或下载了太多模型

请指定你想要的模型，例如 `--only flux2_klein_4B`。不加 `--only` 时，v0.2.5 会停止并显示 `no model selected`，v0.2.4 及更早版本会下载所有已启用的模型。在 v0.2.5 中，你也可以在 `prepare/prepare_models.jsonc` 中把需要的模型设为 `"enabled": true`，之后不加 `--only` 就会下载这些模型。名称见[模型表格](models.md)。

## 提示权重未安装

提示中会写明 VigenFlow 查找的文件夹。

- **还没有下载这个模型**：运行提示中的命令。
- **权重放在其他文件夹**：在 `prepare/prepare_models.jsonc` 中设置 `weights_root`，请看[把权重放在其他文件夹](get-started.md#把权重放在其他文件夹)。在 v0.2.4 及更早版本中，只有下载程序会读取这个设置，请先升级。

## LoRA 风格无法下载

大多数 Civitai LoRA 需要 API 密钥。

- **Windows 或 Ubuntu 软件包**：把密钥填在 `server_running/exe_models/<model>/loras.jsonc` 的 `"civitai_token"` 字段中。分享该文件之前请先删除密钥。
- **Docker**：启动容器时加上 `-e CIVITAI_TOKEN=<your key>`。请看 [LoRA 风格](docker.md#lora-风格)。

## Ubuntu 上没有保存视频

LTX-Video、MiniMax-H3 和 Wan2.2 需要 `ffmpeg` 来保存 MP4。`start.sh` 可以帮你安装，你也可以运行：

```bash
sudo apt install ffmpeg
```

## 生成图像后内存仍被占用

VigenFlow 会保留已加载的模型，让下一张图像启动更快。如果想在每次请求后释放内存，请取消勾选 **Keep denoising weights loaded**。请看[速度和内存](studio.md#速度和内存)。

## Docker 和 Podman

Docker 指南介绍了这些消息：

- [`No NPU in this container: /dev/accel/accel0 is missing`](docker.md#no-npu-in-this-container-devaccelaccel0-is-missing)
- [`Nothing is mounted at /opt/vigenflow/all_model_weights`](docker.md#nothing-is-mounted-at-optvigenflowall_model_weights)

Docker Desktop 和 WSL2 无法访问 NPU。请在 Linux 上使用 Docker Engine 或 Podman。

## 报告问题

请先搜索[已有的 issue](https://github.com/jia1217/vigenflow/issues)。如果没有相同的问题，请新建一个 issue，并写明：

- VigenFlow 的版本和安装方式；
- 处理器型号，以及 Windows 或 Ubuntu 的版本；
- 使用的模型、尺寸和步数；
- 终端中的错误信息，或 `docker logs vigenflow` 的输出。

你也可以在 [Discord](https://discord.gg/87DnMjsccu) 上提问。
