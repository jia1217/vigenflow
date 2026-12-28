<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme-banner-dark.webp">
  <img src="assets/readme-banner-light.webp" width="100%" alt="VigenFlow: images and videos on your AMD Ryzen AI NPU. A prompt flows as data tiles into a chip, and the finished picture rises from it.">
</picture>
</p>

**Create, edit and upscale images, and make short videos, on your own PC with an AMD Ryzen AI NPU.**

[![Join Discord](https://img.shields.io/badge/Join-Discord-5865F2?logo=discord&logoColor=white)](https://discord.gg/87DnMjsccu) [![Read the docs](https://img.shields.io/badge/Read-Docs-8257D4)](https://jia1217.github.io/vigenflow/)

⚡ **Up to 4x faster than the built-in GPU.** Browser UI included, no Python or Docker, and your files stay on your PC.

**[Download for Windows (v0.2.4)](https://github.com/jia1217/vigenflow/releases/download/v0.2.4/vgf_0.2.4_windows_amd64.zip)** · **[Download for Ubuntu (v0.2.4)](https://github.com/jia1217/vigenflow/releases/download/v0.2.4/vgf_0.2.4_ubuntu_amd64.zip)** · **[Docker (Ubuntu)](#-docker-or-podman-ubuntu)** · **[Docs](https://jia1217.github.io/vigenflow/)**<br>**[Get started](#-getting-started)** · **[Models](#-supported-models)** · **[Gallery](#-gallery)** · **[ComfyUI nodes](https://github.com/jia1217/ComfyUI-vigenflow)**

</div>

---

## ✨ What's New in v0.2.4

- **Wan2.2 5B.** A new model in the **Video** group. Make a video of up to 5 seconds at 24 fps from a prompt, or from a prompt and a first frame.
- **Ming-Image 0.2 Design.** A new model in the **Generation** group for posters, UI drafts and other designs with text. It can make images with a **transparent background**. Add one image to edit it.
- **Keep denoising weights loaded** now works with LTX-Video, Wan2.2 and Ming-Image, so the next video or image is usually a few seconds faster.
- **Stop** now works for Wan2.2 and LTX-Video videos.

See the [v0.2.4 release notes](https://github.com/jia1217/vigenflow/releases/tag/v0.2.4) for details, or the [update logs](docs/updated_logs.md) for changes in every version.

<p align="center">
  <a href="assets/examples/v0.2.3/kandinsky-before-after.png"><img src="assets/examples/v0.2.3/kandinsky-before-after.png" width="100%" alt="VigenFlow Studio upscaling a 1024 × 704 cat photo ×2 with Kandinsky ImageSR 2.0. The before/after slider compares the input with the 2048 × 1408 result."></a><br>
  <sub><b>v0.2.3 web UI</b> · Kandinsky ImageSR 2.0, 1024 × 704 → 2048 × 1408 (×2, strength 2) in 27.6 s · <b>Before / after</b> slider</sub>
</p>

<p align="center"><sub><a href="docs/examples/ideogram-4.6-dev.md">Ideogram 4.6 dev example and settings</a> · <a href="docs/examples/minimax-h3.md">MiniMax-H3 examples</a> · <a href="docs/examples/ltx-video-2B.md">LTX-Video 2B examples</a></sub></p>

---

## 🧠 Supported Models

Choose a **model ID** in Studio or use it in the API. In Studio, select the base model and add a reference to edit. To download a model, see [Getting Started](#-getting-started). Click a model name to see its examples.

### Text-to-Image

| Model | Model ID | Weights (BFP16) | Steps | Time | Windows | Ubuntu |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[FLUX.1-schnell](docs/examples/flux1-schnell.md)** | `flux1-schnell` | 27 GB | 4 | 18.2 s | ✅ | ✅ |
| **[FLUX.2-klein-4B](docs/examples/flux2-klein-4B.md)** | `flux2-klein-4B` | 8.6 GB | 4 | 7.7 s | ✅ | ✅ |
| **[FLUX.3 image klein](docs/examples/flux3-image-klein.md)** | `flux3-image-klein` | 11.4 GB | 16 | 29.4 s | ✅ | ✅ |
| **[Ideogram 4.6 dev](docs/examples/ideogram-4.6-dev.md)** | `ideogram-4.6-dev` | 19 GiB | 1, 4, 8 or 12 | 56 s (12 steps) | ✅ | ✅ |
| **[Krea 2 Turbo](docs/examples/krea2-turbo.md)** | `krea2-turbo` | 20.3 GB | 8 | 42.4 s | ✅ | ✅ |
| **[Ming-Image 0.2 Design](docs/examples/ming-image-0.2.md)** | `ming-image-0.2` | 22.5 GB | 12 | 43.6 s | ✅ (v0.2.4) | ✅ (v0.2.4) |
| **[MOSS-Image-SFT](docs/examples/moss-image-sft.md)** | `moss-image-sft` | 16 GB + LoRA | 4 | 12.6 s | ✅ | ✅ |
| **[Qwen Image 2.1 Turbo](docs/examples/qwen-image-2.1-turbo.md)** | `qwen-image-2.1-turbo` | 19.6 GB | 8 | 30.1 s | ✅ | ✅ |
| **[Z-Image-Turbo](docs/examples/z-image-turbo.md)** | `z-image-turbo` | 12 GB | 4 or 8 | 16.8 s (4 steps) | ✅ | ✅ |

**Weights (BFP16)** is the download size of the model weights, which come already converted, mostly to BFP16, the block format the NPU uses. MiniMax-H3 is the exception: its official weights are read from Hugging Face (about 93 GB) and converted on your PC, keeping about 74 GB.

The MOSS row uses its default `turbo4` LoRA. The `dmd8` LoRA uses 8 steps and takes about 23.6 s (one run). Use one or the other, not both. Each is a 1.2 GB download the first time you use it. Without either LoRA, MOSS uses 50 steps and takes about 4.5 minutes.

### Editing and Upscaling

| Model | Model ID | Input images | Steps | Time | Windows | Ubuntu |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[FLUX.2-klein-4B Edit](docs/examples/flux2-klein-4B-edit.md)** | `flux2-klein-4B-edit` | 1–4 | 4 | 17.2 s | ✅ | ✅ |
| **[FLUX.3 image klein Edit](docs/examples/flux3-image-klein-edit.md)** | `flux3-image-klein-edit` | 1–10 | 16 | 65.8 s | ✅ | ✅ |
| **[Ideogram 4.6 dev Edit](docs/examples/ideogram-4.6-dev.md)** | `ideogram-4.6-dev-edit` | 1–10 | 1, 4, 8 or 12 | 70 s (12 steps) | ✅ | ✅ |
| **[Ming-Image 0.2 Design Edit](docs/examples/ming-image-0.2.md#edit-the-poster)** | `ming-image-0.2-edit` | 1 | 12 | 93.8 s | ✅ (v0.2.4) | ✅ (v0.2.4) |
| **[Qwen Image 2.1 Turbo Edit](docs/examples/qwen-image-2.1-turbo-edit.md)** | `qwen-image-2.1-turbo-edit` | 1–10 | 8 | 41.6 s | ✅ | ✅ |
| **[SeedVR2-3B](docs/examples/seedvr2-3B.md)** (upscaling) | `seedvr2-3B` | 1 | 1 | 5.3 s | ✅ | ✅ |
| **[Kandinsky ImageSR 2.0](docs/examples/kandinsky-imagesr-2.0.md)** (upscaling ×1, ×2, ×4) | `kandinsky-imagesr-2.0` | 1 | 1 | 5 s | ✅ (v0.2.3) | ✅ (v0.2.3) |

Each editing model uses the same download as its text-to-image model. Existing API requests can keep using the `-edit` IDs.

Ideogram defaults to 12 steps. Its 19 GiB download includes the FLUX.2 Klein VAE.

### Video

| Model | Model ID | Tasks | Weights (BFP16) | Steps | Time | Windows | Ubuntu |
| --- | --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[LTX-Video 2B](docs/examples/ltx-video-2B.md)** (0.9.8 distilled) | `ltx-video-2B` | Text to video, image to video | 20.0 GB | 10 | about 72 s / 74 s | ✅ | ✅ |
| **[MiniMax-H3](docs/examples/minimax-h3.md)** (LightX2V 4-step LoRA) | `minimax-h3` | Text or image to video, with sound | about 74 GB, converted on your PC (reads about 93 GB) | 4 | about 5.5 min | ✅ (v0.2.1) | ✅ (v0.2.1) |
| **[Wan2.2 5B](docs/examples/wan2.2-5B.md)** (4-step LoRA merged in) | `wan2.2-5B` | Text to video, image to video | 14.4 GB | 4 | about 3 min 40 s | ✅ (v0.2.4) | ✅ (v0.2.4) |

The LTX-Video times are for its default video, text to video / image to video: 1216 × 704, 4 s at 30 fps (121 frames). A 768 × 512, 2 s video takes about 19 s. For image to video, the first frame is center-cropped to the video size. Sizes are 256 to 1280 pixels per side, in multiples of 32. On Ubuntu, LTX-Video needs `ffmpeg` to save the MP4; `start.sh` offers to install it.

The MiniMax-H3 time is for a 5.17 s video (124 frames at 24 fps) at 576 × 768 from a first frame, on Windows. Its default is 1024 × 576. Videos are 124 to 345 frames (5.17 to 14.38 s), 256 to 1024 pixels per side in multiples of 32. On Ubuntu, a 1024 × 576, 5.17 s text-to-video takes about 7 minutes. The Windows package includes the FFmpeg it needs for the sound; on Ubuntu, MiniMax-H3 needs `ffmpeg` like LTX-Video.

The Wan2.2 time is for its default video: 1280 × 704, 5 s at 24 fps (121 frames). At 768 × 448, a 2 s video takes about 33 s and a 5 s video about 75 s. A first frame adds only a few seconds at most, and is center-cropped to the video size. Sizes are 448 to 1280 pixels per side, in multiples of 32; sizes with more pixels than 1280 × 704 allow slightly shorter videos. The videos have no sound. On Ubuntu, Wan2.2 also needs `ffmpeg`.

**Image sizes** range from 16 to 2048 pixels per side, in multiples of 16. FLUX.3 starts at 64 pixels. Ideogram and MOSS start at 256 pixels. Ideogram supports aspect ratios up to 6:1. Ming-Image edits images of up to 1.1 megapixels. SeedVR2-3B makes square images only. Kandinsky ImageSR 2.0 keeps the input's shape and goes up to 4096 pixels per side.

**Image timings** cover one 1024 × 1024 image on a Ryzen AI 9 HX 370 with Ubuntu. The [Ideogram times](docs/benchmark.md) are from one v0.2.2 run per task at 12 steps. The Ming-Image times are the middle result of three v0.2.4 runs. The other image times are from Beta 7, usually the middle result of three runs. Image times exclude model loading. Edits use one reference image. Windows times may differ. See [performance details](docs/performance.md) for how we measure them.

**Licenses:** some models limit commercial use. See [License](#-license) before you choose one.

### Compared with AMD Ryzen AI Software 1.8

AMD's [Ryzen AI Software 1.8](https://ryzenai.docs.amd.com/en/latest/sd_demo.html) runs FLUX.1-schnell and FLUX.2-klein-4B on the NPU as preview demos. On the same Ryzen AI 9 HX 370, VigenFlow is faster with prompts twice as long, and it also runs three models that Ryzen AI 1.8 does not:

| Model | VigenFlow Beta 7 | Ryzen AI Software 1.8 |
| --- | --- | --- |
| FLUX.1-schnell | 18.2 s, 512 text tokens | ~23 s, 256 text tokens |
| FLUX.2-klein-4B | 7.7 s, 512 text tokens | ~10 s, 256 text tokens |
| FLUX.2-klein-4B Edit | 17.2 s | Not supported |
| Krea 2 Turbo | 42.4 s | Not supported |
| Z-Image-Turbo | 16.8 s | Not supported |

All times are for one 1024 × 1024 image, and both FLUX comparisons use 4 steps. In our tests, Ryzen AI 1.8's FLUX demos accept prompts of up to 256 text tokens. VigenFlow uses 512 text tokens so that longer prompts fit.

---

## 🚀 Getting Started

### 1. Check your PC

- **Processor:** AMD Ryzen AI 300 series with an XDNA 2 NPU and AVX-512. VigenFlow is tested on the Ryzen AI 9 HX 370. Other processors may need different NPU files.
- **System:** Windows x64 or Ubuntu 24.04 x86_64.
- **Disk space:** enough for the [models you want](#-supported-models), plus up to 10 GB while they download.

### 🔌 Install the NPU Driver (One Time)

**Windows:** install the NPU driver from [AMD's driver page](https://www.amd.com/en/support/download/drivers.html), then restart. **NPU Compute Accelerator Device** should appear in Device Manager.

**Ubuntu:** install the driver and XRT from the [Lemonade PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable), then reboot:

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms libxrt-npu2 libxrt-utils libboost-program-options1.83.0
sudo reboot
```

After the reboot, `xrt-smi examine` should list the NPU.

### 2. Download a model and start VigenFlow

Download and extract the package for your system (links at the top). Open a terminal in the extracted folder and run the commands below. They use FLUX.2-klein-4B, the fastest image model.

**Windows (PowerShell):**

```powershell
.\prepare\prepare_base.exe --only flux2_klein_4B
.\start_windows.bat --model flux2-klein-4B
```

Open **http://127.0.0.1:11283/**.

**Ubuntu:**

```bash
prepare/prepare_base.exe --only flux2_klein_4B
./start.sh --model flux2-klein-4B
```

Open **http://127.0.0.1:11285/**.

> **Use `--only` to choose a model.** Without it, the command downloads all enabled models in your package. Kandinsky ImageSR 2.0, LTX-Video, MiniMax-H3, Ming-Image and Wan2.2 are only downloaded when you name them.

To download a different model, use one of these names with `--only`:

- **Text-to-image:** `flux1_schnell`, `krea2_turbo`, `moss_image_sft`, `z_image_turbo`
- **Text-to-image and editing:** `flux2_klein_4B`, `flux3_image_klein`, `ideogram_4_6_dev`, `ming_image_0_2` (22.5 GB), `qwen_image_2_1_turbo`
- **Upscaling:** `seedvr2` (4.7 GB), `kandinsky_image_sr` (5 GB)
- **Video:** `ltx_video_2B` (20.0 GB), `wan2_2_5B` (14.4 GB), `minimax_h3` (about 74 GB of BFP16 weights, converted on your PC after you accept its license; see [Model licenses](#model-licenses))

### 3. Make an image

1. Choose a model you downloaded, such as **flux2-klein-4B**.
2. Enter a prompt, then choose an image size and any LoRA styles.
3. Click **Generate image**.

Press **Ctrl+C** in the terminal to stop VigenFlow.

### Upgrading to v0.2.4

1. Stop the v0.2.3 server.
2. Extract v0.2.4 into its own folder, beside your `all_model_weights` folder, to reuse your existing downloads. Don't copy its files into an older VigenFlow folder.
3. To add a new model, run the downloader from the v0.2.4 folder. For Ming-Image, use `ming_image_0_2` instead of `wan2_2_5B`:
   - Windows: `.\prepare\prepare_base.exe --only wan2_2_5B`
   - Ubuntu: `prepare/prepare_base.exe --only wan2_2_5B`
4. If you added your own LoRAs, copy those entries into the same model's `loras.jsonc` file in v0.2.4.

Coming from v0.2.2 or older? To add Kandinsky ImageSR 2.0, also run `--only kandinsky_image_sr`.

Coming from v0.2.1 or older? To add Ideogram 4.6 dev, also run `--only ideogram_4_6_dev`, then review the [license](#model-licenses) and type `I agree` if you accept it.

### Upgrading from Beta 8

1. Stop the Beta 8 server.
2. Extract Beta 9 beside your `all_model_weights` folder. The image models keep using the weights you already have.
3. If you use LTX-Video, run the Beta 9 downloader once from the Beta 9 folder. It replaces the Beta 8 LTX-Video weights with the new ones (20.0 GB) that image-to-video needs:
   - Windows: `.\prepare\prepare_base.exe --only ltx_video_2B`
   - Ubuntu: `prepare/prepare_base.exe --only ltx_video_2B`
4. If you added your own LoRAs, copy those entries into the same model's `loras.jsonc` file in Beta 9.

Coming from Beta 7 or older? Also see the [Beta 8 release notes](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.8) for the text-encoder files of FLUX.2, Krea 2 and Z-Image.

### 🐳 Docker or Podman (Ubuntu)

The Dockerfile uses the v0.2.4 Ubuntu package, XRT and `ffmpeg`. In the installer, choose **13** for Ming-Image 0.2 Design or **14** for Wan2.2 5B. On the host you need only the NPU driver ([above](#-install-the-npu-driver-one-time)). Docker Desktop and WSL2 can't see the NPU, so use Docker Engine or Podman on Linux.

**One command:** it checks the driver, installs Docker if you have neither Docker nor Podman, asks which models to download, and starts VigenFlow:

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

Open **http://localhost:11283/**. Run the same command again to update VigenFlow or add models; your weights are kept.

**By hand:** download the weights into a volume once, then start the server:

```bash
docker run --rm -it -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  ghcr.io/jia1217/vigenflow:latest prepare --only flux2_klein_4B

docker run -d --name vigenflow --device /dev/accel --ulimit memlock=-1:-1 \
  -p 127.0.0.1:11283:11283 -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  --restart unless-stopped ghcr.io/jia1217/vigenflow:latest --model flux2-klein-4B
```

`--device /dev/accel` gives the container the NPU, and `--ulimit memlock=-1:-1` is needed for the NPU buffers. Use the same `--only` names as above, for example `--only ltx_video_2B` for video. See `docker logs -f vigenflow` for the log, and `docker stop vigenflow` to stop it. The [Docker and Podman guide](docs/docker.md) covers Podman, Docker Compose, LoRA tokens, the API and troubleshooting.

### Other ways to install

- **[Quick Install](docs/quick-install.md):** one command installs VigenFlow and the models you choose. On Windows, it installs the latest release. On Ubuntu, it uses the Docker image above.
- **[ComfyUI nodes](https://github.com/jia1217/ComfyUI-vigenflow):** use VigenFlow in ComfyUI. Existing workflows can keep using their `-edit` model IDs.
- **[OpenWebUI](docs/openwebui.md) (optional):** connect it to VigenFlow's OpenAI-compatible API. Tested with Open WebUI v0.11.4.
- **[Beta 3 manual setup](docs/installation.md):** instructions for the older release packages.

---

## 💡 Using VigenFlow

- **Live preview** is on by default for supported models. Turn it off in **Advanced settings** without changing the final image. With **Keep denoising weights loaded** enabled, you can reuse the weights after clicking **Stop**.
- **Edit images:** choose a model under **Generation**, click **Add reference** and describe the change. Type **@** in the prompt to mention an image. Use the before/after slider to compare the result.
- **Make a transparent image:** choose `ming-image-0.2` and start the prompt with `RGBA, 4-channel, transparent background`.
- **Upscale an image:** choose `seedvr2-3B` or `kandinsky-imagesr-2.0` under **Upscaling**, add an image and click **Upscale image**. You don't need a prompt. SeedVR2 makes a square size you pick. Kandinsky keeps the image's shape: choose **×1 Enhance**, **×2** or **×4**, and set **Strength** under **Advanced settings**.
- **Make a video:** choose `ltx-video-2B`, `wan2.2-5B` or `minimax-h3` in the **Video** group, describe the video and generate. The result is an MP4 (with sound for MiniMax-H3). To start from an image, add it under **First frame (optional)**; MiniMax-H3 also takes an optional **Last frame**.
- **Keep the model loaded:** this is on by default, so the next image with the same model, size and LoRAs starts faster. It also works for LTX-Video and Wan2.2 videos of the same size and length. It uses memory between requests (for example about 8 GB for FLUX.2-klein-4B, 7 GB for Wan2.2 and 3 GB for LTX-Video). To free the memory after every request, untick **Keep denoising weights loaded**.
- **Use LoRA styles:** select them in the browser. Ideogram, Ming-Image, SeedVR2-3B and Kandinsky ImageSR 2.0 use base weights only. To add or remove styles, edit `server_running/exe_models/<model>/loras.jsonc`, then refresh the page. Most Civitai downloads need your API key in that file's `"civitai_token"` field. Remove the key before you share the file.
- **Reuse prompts:** save a prompt with **Save as preset**, then type **/** in the prompt box to use it again.
- **Save every image:** add `-k true` to the start command. Images are saved in `server_running/images`.
- **Change the port:** add `--port 11286` on Windows, or run `VGF_PORT=11290 ./start.sh` on Ubuntu.

---

## 🎨 Gallery

These images were made on the NPU at **1024 × 1024**. Click one to see more examples and prompts, or open the **[full gallery](docs/gallery.md)**.

<!-- One image per text-to-image model here, up to five per row; the editing table below shows an input image and its edits. Each model's full set and prompts go in docs/gallery.md. -->
<table>
  <tr>
    <td width="20%" align="center" valign="top"><a href="docs/gallery.md#flux1-schnell"><img src="assets/gallery/flux1_1.jpg" width="100%" alt="A reading nook with a sleeping orange cat"></a><br><sub><b>FLUX.1-schnell</b></sub></td>
    <td width="20%" align="center" valign="top"><a href="docs/gallery.md#flux2-klein-4b"><img src="assets/gallery/flux2_3.jpg" width="100%" alt="Paper-cut art of a koi among lotus flowers"></a><br><sub><b>FLUX.2-klein-4B</b></sub></td>
    <td width="20%" align="center" valign="top"><a href="docs/gallery.md#krea-2-turbo"><img src="assets/gallery/krea2_1.jpg" width="100%" alt="A young woman holding a purple bellflower in a sunlit forest"></a><br><sub><b>Krea 2 Turbo</b></sub></td>
    <td width="20%" align="center" valign="top"><a href="docs/gallery.md#qwen-image-21-turbo"><img src="assets/gallery/qwen_image_2_1_turbo_3.webp" width="100%" alt="A Qwen Coffee storefront with Chinese and English signage"></a><br><sub><b>Qwen Image 2.1 Turbo</b></sub></td>
    <td width="20%" align="center" valign="top"><a href="docs/gallery.md#z-image-turbo"><img src="assets/gallery/zimage_1.jpg" width="100%" alt="Portrait of an elderly fisherman"></a><br><sub><b>Z-Image-Turbo</b></sub></td>
  </tr>
</table>

**Image editing** with Qwen Image 2.1 Turbo Edit, starting from the Krea 2 Turbo image above:

<table>
  <tr>
    <td width="25%" align="center" valign="top"><a href="docs/gallery.md#qwen-image-21-turbo-edit"><img src="assets/gallery/krea2_1.jpg" width="100%" alt="Input: a young woman holding a purple bellflower in a sunlit forest"></a><br><sub><b>Input image</b></sub></td>
    <td width="25%" align="center" valign="top"><a href="docs/gallery.md#qwen-image-21-turbo-edit"><img src="assets/gallery/qwen_image_2_1_turbo_edit_1.webp" width="100%" alt="The same woman shown full length in her white dress and shoes on a forest path"></a><br><sub><b>Full-body shot</b></sub></td>
    <td width="25%" align="center" valign="top"><a href="docs/gallery.md#qwen-image-21-turbo-edit"><img src="assets/gallery/qwen_image_2_1_turbo_edit_2.webp" width="100%" alt="The same woman redrawn as a full-color manga illustration"></a><br><sub><b>Manga style</b></sub></td>
    <td width="25%" align="center" valign="top"><a href="docs/gallery.md#qwen-image-21-turbo-edit"><img src="assets/gallery/qwen_image_2_1_turbo_edit_3.webp" width="100%" alt="The same woman with her white dress changed to pink"></a><br><sub><b>Pink dress</b></sub></td>
  </tr>
</table>

**Multi-reference editing** (Beta 7): three reference images combined into one edit.

<table>
  <tr>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta7/flux2-edit-multi-reference.png"><img src="assets/examples/beta7/flux2-edit-multi-reference.png" width="100%" alt="VigenFlow Studio with FLUX.2-klein-4B Edit and three reference images: a cartoon rabbit, a duck in a brown jacket, and a duck wearing sunglasses. The before/after view shows the rabbit wearing the brown jacket and black sunglasses"></a><br><sub><b>FLUX.2-klein-4B Edit · 3 reference images</b><br>1024 × 1024 · 65 s</sub></td>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta7/qwen-edit-multi-reference.png"><img src="assets/examples/beta7/qwen-edit-multi-reference.png" width="100%" alt="VigenFlow Studio with Qwen Image 2.1 Turbo Edit and the same three reference images. The before/after view shows the rabbit wearing the brown jacket and black sunglasses"></a><br><sub><b>Qwen Image 2.1 Turbo Edit · 3 reference images</b><br>1024 × 1024 · 84 s (Beta 6: 93 s)</sub></td>
  </tr>
</table>

<details>
<summary><b>More examples from Beta 4: LoRA styles and image editing</b></summary>

#### Generated images

<table>
  <tr>
    <td width="33%" align="center" valign="top"><a href="assets/examples/beta4/flux1-figure.png"><img src="assets/examples/beta4/flux1-figure.png" width="100%" alt="A figure-style character with silver hair, a red coat and a rose-trimmed hat in a snowy setting"></a><br><sub><b>FLUX.1-schnell</b><br>Figure-style portrait</sub></td>
    <td width="33%" align="center" valign="top"><a href="assets/examples/beta4/qwen-moonlit-portrait.png"><img src="assets/examples/beta4/qwen-moonlit-portrait.png" width="100%" alt="An anime character in a black dress standing among flowers under a full moon"></a><br><sub><b>Qwen Image 2.1 Turbo</b><br>Moonlit anime portrait</sub></td>
    <td width="33%" align="center" valign="top"><a href="assets/examples/beta4/qwen-gym-portrait.png"><img src="assets/examples/beta4/qwen-gym-portrait.png" width="100%" alt="An anime character with blue hair and a navy hoodie sitting in a sunlit gym"></a><br><sub><b>Qwen Image 2.1 Turbo</b><br>Input for the hair-color edit below</sub></td>
  </tr>
</table>

#### LoRA styles

<table>
  <tr>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/flux1-asian-mix.png"><img src="assets/examples/beta4/flux1-asian-mix.png" width="100%" alt="VigenFlow UI with FLUX.1-schnell and Asian Mix LoRA selected, showing a portrait outside a temple"></a><br><sub><b>FLUX.1-schnell · Asian Mix LoRA / LoKr</b><br>832 × 1216</sub></td>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/z-image-anime.png"><img src="assets/examples/beta4/z-image-anime.png" width="100%" alt="VigenFlow UI with Z-Image-Turbo and Anime Style LoRA selected, showing a character leaning on a retro television"></a><br><sub><b>Z-Image-Turbo · Anime Style LoRA</b><br>768 × 1344 · 8 steps</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/krea2-melancholy.png"><img src="assets/examples/beta4/krea2-melancholy.png" width="100%" alt="VigenFlow UI with Krea 2 Turbo and Melancholy LoRA selected, showing a ballet dancer in a mirrored costume holding two lights"></a><br><sub><b>Krea 2 Turbo · Melancholy</b><br>1328 × 1936 custom size</sub></td>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/krea2-engraved-portraits.png"><img src="assets/examples/beta4/krea2-engraved-portraits.png" width="100%" alt="VigenFlow UI with Krea 2 Turbo and Wall Street Journal Style selected, showing three black-and-white engraved portraits"></a><br><sub><b>Krea 2 Turbo · Wall Street Journal Style</b><br>1152 × 896</sub></td>
  </tr>
</table>

#### Image editing

<table>
  <tr>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/qwen-edit-hair-color.png"><img src="assets/examples/beta4/qwen-edit-hair-color.png" width="100%" alt="VigenFlow Qwen editing UI comparing an anime character's original blue hair with the edited red hair"></a><br><sub><b>Hair-color change · Consistency LoRA</b><br>1216 × 832<br>Change the girl's hair color to red.</sub></td>
    <td width="50%" align="center" valign="top"><a href="assets/examples/beta4/qwen-edit-realistic-style.png"><img src="assets/examples/beta4/qwen-edit-realistic-style.png" width="100%" alt="VigenFlow Qwen editing UI comparing an anime-style winged character holding a kitten with a more realistic version"></a><br><sub><b>Anime-to-realistic style conversion</b><br>832 × 1216<br>Convert the anime style in the image into a realistic style.</sub></td>
  </tr>
</table>

</details>

**Videos:** [v0.2 speed demo](https://www.youtube.com/watch?v=2mQH2Q0H6Nc&list=PLcZNuhm1Td94) · [Setup walkthrough with OpenWebUI Desktop](https://youtu.be/kZaqCE0LnRA?si=5h6zOFKBfm6EKJv9)

---

## 🔧 Troubleshooting

### Ubuntu: `run.exe failed with exit code 134` for every model

The AMD XDNA driver built into some Linux kernels rejects the messages that XRT 2.25 sends to the NPU. This was reported on kernel `7.0.0-38`. Every model worker then stops, `vgf-serve` prints `run.exe failed with exit code 134`, and `sudo dmesg` shows lines like these:

```text
Message callback ret -22
Channel in bad state
```

To fix it, install the driver from the Lemonade PPA and reboot. The `amdxdna-dkms` package builds the driver for your kernel, and it is loaded instead of the built-in one:

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms
sudo reboot
```

After the reboot, `modinfo -n amdxdna` should print a path that contains `updates/dkms`, and `xrt-smi examine` should list the NPU.

---

## 🔜 Next Steps

- [ ] **VOSR2** image upscaling

Which model should come next? Vote in [issue #4](https://github.com/jia1217/vigenflow/issues/4).

---

## 🤝 Contributing

Bug reports, ideas, code, documentation and hardware tests are all welcome. Open an [issue](https://github.com/jia1217/vigenflow/issues) or a [pull request](https://github.com/jia1217/vigenflow/pulls).

Thank you to everyone who contributes! Special thanks to [@olwaht](https://github.com/olwaht), who designed the Vigen Studio web UI and its multi-reference editing.

---

## 📚 Citation and Acknowledgement

If you use VigenFlow in research, publications, benchmarks or projects built on its code, please cite it with GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff). Include the version or commit you used. If its implementation or design ideas help your work, we'd appreciate an acknowledgement and a link.

If your project or product uses VigenFlow, please add this to its README, project page or product:

```markdown
Powered by [VigenFlow](https://github.com/jia1217/vigenflow)
```

---

## 📄 License

VigenFlow's source code uses the [Apache License 2.0](LICENSE). **Model weights and LoRAs have their own licenses**, including the BFP16 weights; see [MODEL_LICENSES.md](MODEL_LICENSES.md). Third-party libraries are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Model licenses

Check [MODEL_LICENSES.md](MODEL_LICENSES.md) before using a model commercially. The downloader asks you to accept the terms for the following six models.

- **FLUX.3 image klein:** non-commercial use. You can use generated images commercially only if you and your affiliates have less than USD 5 million in annual revenue. See the [FLUX Kommunity License](https://bfl.ai/licensing).
- **Ideogram 4.6 dev** uses the [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). See section 2 for the US$1 million annual revenue threshold, affiliate rules and restrictions on commercial model services.
- **Krea 2 Turbo:** limited commercial use. See the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing).
- **Qwen Image 2.1 Turbo:** research and evaluation only. Commercial use needs a separate license.
- **MiniMax-H3:** no rights in the United States, the EU, the UK or South Korea unless MiniMax grants you a license. Elsewhere, its Acceptable Use Policy applies, commercial products must show "MiniMax H3", and more than US$20 million in revenue needs MiniMax's written permission. See the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
- **LTX-Video 2B:** companies with US$10 million or more in annual revenue need a separate agreement with Lightricks for commercial use. See the [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt).

The other models use Apache-2.0 or MIT.
