# 用 Docker 或 Podman 运行 VigenFlow

Dockerfile 打包了 [VigenFlow v0.2.5](https://github.com/jia1217/vigenflow/releases/tag/v0.2.5)，包括 Studio、API 服务器、模型下载程序、XRT 和 `ffmpeg`。镜像中有十个图像生成模型、六种编辑模式、SeedVR2 和 Kandinsky ImageSR 2.0 放大模型以及三个视频模型的 NPU 文件。主机需要 NPU 驱动和容器引擎。模型权重和 LoRA 保存在单独的卷中。

## 快速开始

在装有 Ubuntu 24.04 的 Ryzen AI 300 系列笔记本上，一条命令就能完成全部设置：

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

安装脚本会执行以下步骤：

1. 检查 NPU 驱动。如果没有，脚本可以帮你安装；安装后请重启，再运行同一条命令。
2. 如果 Docker 和 Podman 都没有安装，则安装 Docker。
3. 询问要下载哪些模型。按 Enter 选择 FLUX.2-klein-4B，或输入多个编号，用空格分隔。
4. 启动 VigenFlow，并显示 Studio 的地址 <http://localhost:11283/>。

| 编号 | 模型 | 下载名称 |
| --- | --- | --- |
| 1 | FLUX.2-klein-4B | `flux2_klein_4B` |
| 2 | Z-Image-Turbo | `z_image_turbo` |
| 3 | Krea 2 Turbo | `krea2_turbo` |
| 4 | FLUX.1-schnell | `flux1_schnell` |
| 5 | Qwen Image 2.1 Turbo | `qwen_image_2_1_turbo` |
| 6 | FLUX.3 image klein | `flux3_image_klein` |
| 7 | SeedVR2-3B | `seedvr2` |
| 8 | MOSS-Image-SFT | `moss_image_sft` |
| 9 | LTX-Video 2B | `ltx_video_2B` |
| 10 | MiniMax H3 | `minimax_h3` |
| 11 | [Ideogram 4.6 dev](../examples/ideogram-4.6-dev.md) | `ideogram_4_6_dev` |
| 12 | Kandinsky ImageSR 2.0 | `kandinsky_image_sr` |
| 13 | Ming-Image 0.2 Design | `ming_image_0_2` |
| 14 | Wan2.2 5B | `wan2_2_5B` |
| 15 | [MiniMax-H3-Image](../examples/minimax-h3-image.md) | `minimax_h3_image` |

在 **Generation** 下选择 FLUX.2、FLUX.3、Qwen、Ideogram、Ming-Image 或 MiniMax-H3-Image，再添加参考图，就可以编辑图像。移除所有参考图，则根据文字生成。**Live preview** 在支持的模型上默认开启。点击 **Stop** 可以中断运行。Ideogram 的两种任务共用一份 19 GiB 的下载，其中包含 FLUX.2 Klein VAE。

在 **Upscaling** 下，选择 SeedVR2 可以输出正方形图像；选择 Kandinsky ImageSR 2.0 可以增强（×1）或放大（×2、×4）图像，并保持宽高比。在 **Video** 下，Wan2.2、LTX-Video 和 MiniMax H3 接受提示词和可选的首帧。MiniMax H3 还接受尾帧，以及声音和音乐的描述。

再次运行同一条命令，可以更新 VigenFlow 或添加模型。安装脚本的所有设置见 [`docker/install.sh`](../../docker/install.sh)。

把 `VIGENFLOW_MODELS` 设为表中下载名称的列表，用逗号分隔。`VIGENFLOW_MODELS=all` 表示全部十五套权重，包括三个视频模型。

如果要无人值守下载，请先阅读[模型许可证](../../MODEL_LICENSES.md)，并只为你接受的条款设置变量。每个变量对应一个模型。没有设置时，下载程序会在终端中询问；如果没有终端，则跳过需要接受条款的新下载。

| 模型 | 安装脚本设置 |
| --- | --- |
| Krea 2 Turbo | `VIGENFLOW_ACCEPT_KREA_LICENSE=yes` |
| Qwen Image 2.1 Turbo | `VIGENFLOW_ACCEPT_QWEN_LICENSE=yes` |
| FLUX.3 image klein | `VIGENFLOW_ACCEPT_FLUX3_LICENSE=yes` |
| LTX-Video 2B | `VIGENFLOW_ACCEPT_LTX_LICENSE=yes` |
| MiniMax H3 | `VIGENFLOW_ACCEPT_MINIMAX_H3_LICENSE=yes` |
| MiniMax-H3-Image | `VIGENFLOW_ACCEPT_MINIMAX_H3_IMAGE_LICENSE=yes` |
| Ideogram 4.6 dev | `VIGENFLOW_ACCEPT_IDEOGRAM_LICENSE=yes` |

VigenFlow 不重新分发 MiniMax H3 权重：`minimax_h3` 会从 Hugging Face 下载官方文件，在容器中转换，并存入权重卷。MiniMax H3 Community License 在美国、欧盟、英国和韩国不授予任何权利；如果你在这些地区，请先向 MiniMax 申请许可证：<https://platform.minimax.io/h3-license> 。

MiniMax-H3-Image 的方式相同，但有自己的许可证。除非 MiniMax 向你授予[许可证](https://platform.minimax.io/console/license)，否则它在上述地区同样不授予任何权利。它会读取约 93 GB，占用 64 GiB 磁盘空间。如果卷中已有 MiniMax H3，则读取约 41 GB，占用 24 GiB，所以两个都要用时，请先下载 MiniMax H3。

### 从 v0.2.4 更新

v0.2.5 镜像发布后，再次运行安装脚本。它会替换容器，并继续使用 `vigenflow-weights` 卷。选择一个已安装的模型可以保持现有设置，或选择 **15** 添加 MiniMax-H3-Image。要明确指定它，请在[启动服务器](#启动服务器)时使用 `--model minimax-h3-image`。

如果你自己运行 `prepare`，请写明模型：从 v0.2.5 开始，不加 `--only` 就不会下载任何内容。

### 从 v0.2.3 更新

v0.2.4 镜像发布后，再次运行安装脚本。它会替换容器，并继续使用 `vigenflow-weights` 卷。选择一个已安装的模型可以保持现有设置，也可以添加 Ming-Image 0.2 Design（**13**，22.5 GB）或 Wan2.2 5B（**14**，14.4 GB）。要明确指定模型，请在[启动服务器](#启动服务器)时使用 `--model ming-image-0.2` 或 `--model wan2.2-5B`。

### 从 v0.2.2 更新

v0.2.3 镜像发布后，再次运行安装脚本。它会替换容器，并继续使用 `vigenflow-weights` 卷。选择一个已安装的模型可以保持现有设置，或选择 **12** 添加 Kandinsky ImageSR 2.0。要明确指定它，请在[启动服务器](#启动服务器)时使用 `--model kandinsky-imagesr-2.0`。

### 从 v0.2.1 更新

v0.2.2 镜像发布后，再次运行安装脚本。它会替换容器，并继续使用 `vigenflow-weights` 卷。选择一个已安装的模型可以保持现有设置，或选择 **11** 添加 Ideogram。如果安装了 Z-Image，它就是默认模型，否则默认使用第一个已安装的图像模型。要明确指定 Ideogram，请在[启动服务器](#启动服务器)时使用 `--model ideogram-4.6-dev`。

### 从 Beta 9 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用，Beta 9 的模型不需要重新下载。v0.2.1 新增了 MiniMax H3：要使用它，请选择 **10**（或 `VIGENFLOW_MODELS=minimax_h3`），并同时选上已有的模型。

### 从 Beta 8 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用。Beta 9 为 LTX-Video 2B 增加了图生视频，需要重新下载 LTX-Video（20.0 GB，Beta 8 为 18.6 GB）：如果你使用 LTX-Video，请选择 **9**（或 `VIGENFLOW_MODELS=ltx_video_2B`），并同时选上已有的模型，下载程序会替换 Beta 8 的 LTX-Video 权重。

### 从 Beta 7 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用。从 Beta 8 开始，图像模型会在两张图像之间保留去噪权重，因此用相同的模型和尺寸生成下一张图像时启动更快；在浏览器界面中取消勾选 **Keep denoising weights loaded**，可以在每张图像之后释放这部分内存。要添加 LTX-Video 2B，请选择 **9**（或 `VIGENFLOW_MODELS=ltx_video_2B`），并同时选上已有的模型。安装脚本为 FLUX.2、Krea 2 或 Z-Image 运行 `prepare` 时，下载程序还会写入加载更快的文本编码器文件。

### 从 Beta 6 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用。如果你使用 FLUX.1-schnell，建议更新，因为 Beta 6 有时会用相同的种子生成不同的图像。要添加 MOSS-Image-SFT，请选择 **8**（或 `VIGENFLOW_MODELS=moss_image_sft`），并同时选上已有的模型。

### 从 Beta 5 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用。要添加 FLUX.3 image klein，请选择 **6**（或 `VIGENFLOW_MODELS=flux3_image_klein`），并同时选上已有的模型。菜单中 SeedVR2-3B 现在是 **7**。

### 从 Beta 4 更新

再次运行安装脚本。它会拉取最新镜像并重启 `vigenflow` 容器；`vigenflow-weights` 卷中的权重会继续使用，权重路径没有变化。要添加 SeedVR2-3B 放大模型，请选择 **7**（或 `VIGENFLOW_MODELS=seedvr2`），并同时选上已有的模型。

### 从 Beta 3 更新

再次运行安装脚本。它会拉取新镜像并重启 `vigenflow` 容器。已下载的权重保留在 `vigenflow-weights` 卷中，会继续使用。以后请使用自带的界面 <http://localhost:11283/> ：Docker 安装不再启动 OpenWebUI。安装脚本不会改动 Beta 3 安装的 OpenWebUI 容器（`vigenflow-webui`），只会显示删除该容器及其聊天记录的命令。兼容 OpenAI 的 API 仍在 `http://127.0.0.1:11283/v1`。

本页其余部分介绍如何手动完成同样的步骤。

## 系统要求

- 带 XDNA 2 NPU 的 AMD Ryzen AI 300 系列处理器，与发布的软件包要求相同。模型工作进程使用 AVX-512，这些处理器都支持。
- 装有 AMD XDNA 驱动的 Linux 主机。从 [Lemonade PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable)（Ubuntu）安装 `amdxdna-dkms`，然后重启：

  ```bash
  sudo add-apt-repository ppa:lemonade-team/stable
  sudo apt update
  sudo apt install amdxdna-dkms
  sudo reboot
  ```

  主机不需要 XRT，镜像中已经包含。用 `ls -l /dev/accel/accel0` 检查 NPU 是否存在。
- Docker Engine 或 Podman。Docker Desktop 不能用：它在虚拟机中运行容器，虚拟机访问不到 NPU。
- 全部十五套权重约需 300 GB 磁盘空间（转换 MiniMax H3 时约需 80 GB 可用空间），每个 MOSS LoRA 1.2 GB，下载过程中最多还需要 10 GB。单独使用 Qwen 约需 19.6 GB，可用于两种任务。

## 获取镜像

拉取已发布的镜像：

```bash
docker pull ghcr.io/jia1217/vigenflow:latest
```

v0.2.5 发布后，如果要固定使用这个版本，请把命令中的 `ghcr.io/jia1217/vigenflow:latest` 都换成 `ghcr.io/jia1217/vigenflow:0.2.5`。

也可以在本仓库的检出目录中自己构建：

```bash
docker build -f docker/Dockerfile -t ghcr.io/jia1217/vigenflow:latest .
```

构建时会下载 v0.2.5 的 Ubuntu 发布 ZIP，检查 SHA-256 和版本，并按 ZIP 中的结构放置文件。然后检查软件包的文件哈希和每个程序的运行库。如果构建机器支持 AVX-512，还会用 `--help` 启动每个工作进程。构建不需要 NPU。

## 下载模型权重（一次）

权重保存在命名卷 `vigenflow-weights` 中：

```bash
docker run --rm -it \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  ghcr.io/jia1217/vigenflow:latest prepare --only flux2_klein_4B
```

在 `--only` 后写上要下载的模型的[下载名称](#快速开始)，用逗号分隔。例如，`prepare --only ideogram_4_6_dev,z_image_turbo` 会下载用于生成和编辑的 Ideogram，以及 Z-Image-Turbo。从 v0.2.5 开始，不加 `--only` 时 `prepare` 不会下载任何内容。`prepare --list` 会列出所有名称。

请保留 `-it`，这样下载程序才能显示需要接受的许可证，并让你输入 `I agree`。`--accept_license` 选项表示接受本次命令所选全部模型的条款。

以后随时可以再次运行同一条命令来更新权重，它只会下载有变化的模型。

如果你已经用发布的软件包下载过权重，可以用那个文件夹代替卷：在这里和下面的命令中，把 `-v vigenflow-weights:...` 换成 `-v /path/to/all_model_weights:/opt/vigenflow/all_model_weights`。

## 启动服务器

```bash
docker run -d --name vigenflow \
  --device /dev/accel \
  --ulimit memlock=-1:-1 \
  -p 127.0.0.1:11283:11283 \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  --restart unless-stopped \
  ghcr.io/jia1217/vigenflow:latest --model flux2-klein-4B
```

然后打开 **http://localhost:11283/** 。

- `--device /dev/accel` 让容器可以使用 NPU。
- `--ulimit memlock=-1:-1` 让 XRT 可以锁定 NPU 缓冲区的内存。Docker 的默认上限通常是 8 MB，太低了。
- `-p 127.0.0.1:11283:11283` 让服务器只能从本机访问。`vgf-serve` 没有身份验证，所以只应在你信任的网络中开放其他地址。

服务器选项写在镜像名称之后，与 `vgf-serve` 相同。`--model` 设置默认模型；不写时默认为 Z-Image-Turbo。如果你下载的是其他模型，请写它的名称：

```bash
docker run ... ghcr.io/jia1217/vigenflow:latest --model krea2-turbo
```

运行 `docker run --rm ghcr.io/jia1217/vigenflow:latest --help` 可以查看所有选项。

用 `docker logs -f vigenflow` 查看服务器日志，用 `docker stop vigenflow` 停止服务器。日志会显示每张图像或每个视频的用时。

### LoRA 风格

Studio 会列出支持 LoRA 的模型可用的风格。Ideogram 只使用基础权重。风格的权重在首次使用时下载到权重卷的 `<model>/loras/` 中，因此更新后仍会保留。从 Civitai 下载大多需要 [Civitai API 密钥](https://civitai.com/user/account)：用 `-e CIVITAI_TOKEN=<your key>` 传给容器（需要授权的 Hugging Face LoRA 用 `-e HF_TOKEN=<token>`）。如果设置了 `CIVITAI_TOKEN` 和 `HF_TOKEN`，安装脚本会把它们传给容器：

```bash
curl -fsSL .../install.sh | CIVITAI_TOKEN=<your key> bash
```

风格列表就是软件包中各兼容工作进程的 `loras.jsonc` 文件，位于容器的 `/opt/vigenflow/app/server_running/exe_models/<worker>/`。要添加或删除风格，请复制出一份列表，编辑后再挂载回去：

```bash
docker cp vigenflow:/opt/vigenflow/app/server_running/exe_models/flux1_schnell/loras.jsonc .
# edit loras.jsonc, then add this to the docker run command and start a new container:
#   -v "$PWD/loras.jsonc:/opt/vigenflow/app/server_running/exe_models/flux1_schnell/loras.jsonc"
```

修改已挂载的列表后，刷新浏览器即可生效，不需要重启。

### 检查 API

```bash
curl http://127.0.0.1:11283/v1/models

curl http://127.0.0.1:11283/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "flux2-klein-4B", "prompt": "a red fox sitting in fresh snow, photo", "response_format": "b64_json"}' \
  | python3 -c 'import sys, json, base64; open("fox.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

第二条命令会写入 `fox.png`，用时与 [README 模型表格](models.md)中该模型的时间相近。

Qwen 的文生图和编辑使用同一个服务器。下载 Qwen 权重（`prepare --only qwen_image_2_1_turbo`）后，可以先生成再编辑一张 PNG：

```bash
curl -fS http://127.0.0.1:11283/v1/images/generations \
  -H 'Content-Type: application/json' -H 'Accept: image/png' \
  -d '{"model":"qwen-image-2.1-turbo","prompt":"a red fox in snow"}' -o generated.png
curl -fS http://127.0.0.1:11283/v1/images/edits \
  -H 'Accept: image/png' -F model=qwen-image-2.1-turbo-edit \
  -F 'prompt=make it night time' -F image=@generated.png -o edited.png
```

下载 LTX-Video 权重（`prepare --only ltx_video_2B`）后，可以生成一个 2 秒的 MP4（768 × 512 约需 19 秒）：

```bash
curl -fS http://127.0.0.1:11283/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-video-2B","prompt":"a penguin walking on the beach","size":"768x512","seconds":2,"response_format":"b64_json"}' \
  | python3 -c 'import sys, json, base64; open("penguin.mp4", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

### Podman

把 `docker` 换成 `podman`，同样的命令也能用。Podman 不以 root 运行时，锁定内存的上限不能超过你自己的上限，所以请保留你的上限；同时保留你的用户组，让容器可以打开 NPU：

```bash
podman run -d --name vigenflow \
  --device /dev/accel \
  --ulimit host \
  --group-add keep-groups \
  -p 127.0.0.1:11283:11283 \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  ghcr.io/jia1217/vigenflow:latest --model flux2-klein-4B
```

直接运行发布的软件包时，`vgf-serve` 使用的也是你自己的上限。如果 `ulimit -l` 输出的数字很小，例如 8192，请在 `/etc/security/limits.d/` 中提高上限，然后重新登录。在 Fedora 和其他使用 SELinux 的系统上，挂载主机文件夹时请加上 `:Z`（`-v /path/to/all_model_weights:/opt/vigenflow/all_model_weights:Z`）。

## Docker Compose

[`docker/compose.yaml`](../../docker/compose.yaml) 用上面的选项启动服务器。请在仓库根目录运行：

```bash
docker compose -f docker/compose.yaml run --rm vigenflow prepare --only z_image_turbo    # once
docker compose -f docker/compose.yaml up -d
```

然后打开 <http://localhost:11283/> 。Compose 会把你的 shell 中的 `CIVITAI_TOKEN` 和 `HF_TOKEN` 传给服务器。如果要构建镜像而不是拉取，请先运行 `docker compose -f docker/compose.yaml build`。

如果只使用 Qwen，请明确指定它的权重和服务器默认模型：

```bash
docker compose -f docker/compose.yaml run --rm vigenflow prepare --only qwen_image_2_1_turbo
VIGENFLOW_MODEL=qwen-image-2.1-turbo docker compose -f docker/compose.yaml up -d
```

## 故障排查

### `No NPU in this container: /dev/accel/accel0 is missing`

启动容器时加上 `--device /dev/accel`。如果主机上也没有 `/dev/accel/accel0`，说明没有加载 AMD XDNA 驱动：请按[系统要求](#系统要求)安装 `amdxdna-dkms` 并重启。

### 所有图像都报 `run.exe failed with exit code 134`

在主机上查看 `sudo dmesg`。如果有 `Message callback ret -22` 或 `Channel in bad state` 这样的内容，说明主机的 NPU 驱动与镜像中的 XRT 不兼容：某些内核自带的驱动不能与 XRT 2.25 一起使用。请按[系统要求](#系统要求)在主机上从 Lemonade PPA 安装 `amdxdna-dkms`，并保持更新，因为镜像始终使用 PPA 中最新的 XRT。

如果错误提到分配 buffer object，或出现 `Cannot allocate memory`，说明锁定内存的上限太低：请加上 `--ulimit memlock=-1:-1`（Docker），或提高你自己的上限（无 root 的 Podman）。

### `Illegal instruction`，或退出代码 132

模型工作进程需要支持 AVX-512 的 CPU，例如 Ryzen AI 300 系列。

### LoRA 风格下载失败

大多数 Civitai LoRA 需要 API 密钥：启动容器时加上 `-e CIVITAI_TOKEN=<your key>`，请看 [LoRA 风格](#lora-风格)。

### `Nothing is mounted at /opt/vigenflow/all_model_weights`

`prepare` 不会把权重下载到容器内部，因为删除容器时权重会丢失。请加上上面介绍的 `-v` 选项。

## 镜像中的第三方软件

VigenFlow 自己的代码使用 Apache License 2.0。镜像的其余部分来自未经修改的 Ubuntu 24.04 软件包：基础系统、`ffmpeg` 及其所需的库，以及 Lemonade 团队 PPA 中的 XRT（`libxrt-npu2`）。它们各自保留自己的许可证，版权文件位于镜像中的 `/usr/share/doc/<package>/copyright`。FFmpeg 是 Ubuntu 的构建版本，使用 GNU General Public License 第 2 版或更高版本；视频工作进程把它作为单独的程序运行。

镜像中的 `/opt/vigenflow/third_party/` 有一份简短说明（`README.txt`）和 `packages.tsv`，后者列出每个已安装的软件包及其版本，以及对应的源代码包和版本：

```bash
docker run --rm --entrypoint cat ghcr.io/jia1217/vigenflow:latest /opt/vigenflow/third_party/packages.tsv
```

每个软件包对应版本的源代码都可以从 Ubuntu 获取：使用 `apt-get source <source package>=<source version>`，或访问 `https://launchpad.net/ubuntu/+source/<source package>/<source version>`。在镜像发布后的至少三年内，我们也会应要求提供其中 GPL 和 LGPL 软件包完整的对应源代码，收费不超过传输成本：请新建一个 [issue](https://github.com/jia1217/vigenflow/issues)，并写明镜像标签。

## 维护者：发布镜像

构建、检查和发布镜像的步骤只有英文版，请看 [For maintainers: publishing the image](../docker.md#for-maintainers-publishing-the-image)。
