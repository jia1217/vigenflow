<div align="center">

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme-banner-dark.webp">
  <img src="assets/readme-banner-light.webp" width="100%" alt="VigenFlow: images and videos on your AMD Ryzen AI NPU. A prompt flows as data tiles into a chip, and the finished picture rises from it.">
</picture>
</p>

**Create, edit and upscale images, and make short videos, on your own PC with an AMD Ryzen AI NPU.**

[![Join Discord](https://img.shields.io/badge/Join-Discord-5865F2?logo=discord&logoColor=white)](https://discord.gg/87DnMjsccu) [![Read the paper](https://img.shields.io/badge/arXiv-2612.45582-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.45582) [![Read the docs](https://img.shields.io/badge/Read-Docs-8257D4)](https://jia1217.github.io/vigenflow/)

⚡ **Up to 4x faster than the built-in GPU.** Browser UI included, no Python or Docker, and your files stay on your PC.

**[Download for Windows (v0.2.5)](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip)** · **[Download for Ubuntu (v0.2.5)](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip)** · **[Docker (Ubuntu)](#-docker-or-podman-ubuntu)** · **[Docs](https://jia1217.github.io/vigenflow/)**<br>**[Get started](#-getting-started)** · **[Models](#-supported-models)** · **[Gallery](#-gallery)** · **[ComfyUI nodes](https://github.com/jia1217/ComfyUI-vigenflow)**

🔓 **VigenFlow is open source: bring your own DiT model to the NPU.** Study the full design of three models, from the C++ pipeline to the code on each NPU core, then build on it.<br>**[Explore the source](template/README.md)** · **[Add your own model](template/docs/add_a_model.md)** · **[Contribute](template/CONTRIBUTING.md)**

</div>

---

## ✨ What's New in v0.2.5

- **MiniMax-H3-Image.** A new model in the **Generation** group for large, detailed images of about 4 to 16 megapixels, up to 4736 × 3552. Add one or two images to edit them. Its license excludes the US, the EU, the UK and South Korea unless MiniMax gives you a license.
- **Longer prompts.** Prompts now follow each model's official limit. MOSS-Image-SFT no longer fails with long prompts.
- **Your own weights folder.** Set `weights_root` once and both the downloader and VigenFlow use it.
- **The downloader now needs a model name.** Run `prepare_base.exe` with `--only`; without it, nothing is downloaded.

See the [v0.2.5 release notes](https://github.com/jia1217/vigenflow/releases/tag/v0.2.5) for details, or the [update logs](docs/updated_logs.md) for changes in every version.

<p align="center">
  <a href="assets/examples/v0.2.3/kandinsky-before-after.png"><img src="assets/examples/v0.2.3/kandinsky-before-after.png" width="100%" alt="VigenFlow Studio upscaling a 1024 × 704 cat photo ×2 with Kandinsky ImageSR 2.0. The before/after slider compares the input with the 2048 × 1408 result."></a><br>
  <sub><b>v0.2.3 web UI</b> · Kandinsky ImageSR 2.0, 1024 × 704 → 2048 × 1408 (×2, strength 2) in 27.6 s · <b>Before / after</b> slider</sub>
</p>

---

## 🧠 Supported Models

Click a model name for its examples. The [Models page](https://jia1217.github.io/vigenflow/models) has the download names, sizes, defaults and notes for each model. **Some models limit commercial use or where you can use them;** see [Model licenses](#model-licenses).

### Text-to-Image

| Model | Model ID | Weights (BFP16) | Steps | Time | Windows | Ubuntu |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[FLUX.1-schnell](docs/examples/flux1-schnell.md)** | `flux1-schnell` | 27 GB | 4 | 18.2 s | ✅ | ✅ |
| **[FLUX.2-klein-4B](docs/examples/flux2-klein-4B.md)** | `flux2-klein-4B` | 8.6 GB | 4 | 7.7 s | ✅ | ✅ |
| **[FLUX.3 image klein](docs/examples/flux3-image-klein.md)** | `flux3-image-klein` | 11.4 GB | 16 | 29.4 s | ✅ | ✅ |
| **[Ideogram 4.6 dev](docs/examples/ideogram-4.6-dev.md)** | `ideogram-4.6-dev` | 19 GiB | 1, 4, 8 or 12 | 56 s (12 steps) | ✅ | ✅ |
| **[Krea 2 Turbo](docs/examples/krea2-turbo.md)** | `krea2-turbo` | 20.3 GB | 8 | 42.4 s | ✅ | ✅ |
| **[Ming-Image 0.2 Design](docs/examples/ming-image-0.2.md)** | `ming-image-0.2` | 22.5 GB | 12 | 43.6 s | ✅ (v0.2.4) | ✅ (v0.2.4) |
| **[MiniMax-H3-Image](docs/examples/minimax-h3-image.md)** | `minimax-h3-image` | 64 GiB, converted on your PC (reads about 93 GB) | 6 | about 60 s (2048 × 2048) | ✅ (v0.2.5) | ✅ (v0.2.5) |
| **[MOSS-Image-SFT](docs/examples/moss-image-sft.md)** | `moss-image-sft` | 16 GB + LoRA | 4 | 12.6 s | ✅ | ✅ |
| **[Qwen Image 2.1 Turbo](docs/examples/qwen-image-2.1-turbo.md)** | `qwen-image-2.1-turbo` | 19.6 GB | 8 | 30.1 s | ✅ | ✅ |
| **[Z-Image-Turbo](docs/examples/z-image-turbo.md)** | `z-image-turbo` | 12 GB | 4 or 8 | 16.8 s (4 steps) | ✅ | ✅ |

### Editing and Upscaling

| Model | Model ID | Input images | Steps | Time | Windows | Ubuntu |
| --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[FLUX.2-klein-4B Edit](docs/examples/flux2-klein-4B-edit.md)** | `flux2-klein-4B-edit` | 1–4 | 4 | 17.2 s | ✅ | ✅ |
| **[FLUX.3 image klein Edit](docs/examples/flux3-image-klein-edit.md)** | `flux3-image-klein-edit` | 1–10 | 16 | 65.8 s | ✅ | ✅ |
| **[Ideogram 4.6 dev Edit](docs/examples/ideogram-4.6-dev.md)** | `ideogram-4.6-dev-edit` | 1–10 | 1, 4, 8 or 12 | 70 s (12 steps) | ✅ | ✅ |
| **[Ming-Image 0.2 Design Edit](docs/examples/ming-image-0.2.md#edit-the-poster)** | `ming-image-0.2-edit` | 1 | 12 | 93.8 s | ✅ (v0.2.4) | ✅ (v0.2.4) |
| **[MiniMax-H3-Image Edit](docs/examples/minimax-h3-image.md#edit-an-image)** | `minimax-h3-image-edit` | 1–2 | 6 | about 115 s (2048 × 2048) | ✅ (v0.2.5) | ✅ (v0.2.5) |
| **[Qwen Image 2.1 Turbo Edit](docs/examples/qwen-image-2.1-turbo-edit.md)** | `qwen-image-2.1-turbo-edit` | 1–10 | 8 | 41.6 s | ✅ | ✅ |
| **[SeedVR2-3B](docs/examples/seedvr2-3B.md)** (upscaling) | `seedvr2-3B` | 1 | 1 | 5.3 s | ✅ | ✅ |
| **[Kandinsky ImageSR 2.0](docs/examples/kandinsky-imagesr-2.0.md)** (upscaling ×1, ×2, ×4) | `kandinsky-imagesr-2.0` | 1 | 1 | 5 s | ✅ (v0.2.3) | ✅ (v0.2.3) |

Each editing model uses the same download as its text-to-image model. In Studio, select the base model and add a reference image.

### Video

| Model | Model ID | Tasks | Weights (BFP16) | Steps | Time | Windows | Ubuntu |
| --- | --- | --- | ---: | ---: | ---: | :---: | :---: |
| **[LTX-Video 2B](docs/examples/ltx-video-2B.md)** (0.9.8 distilled) | `ltx-video-2B` | Text to video, image to video | 20.0 GB | 10 | about 72 s / 74 s | ✅ | ✅ |
| **[MiniMax-H3](docs/examples/minimax-h3.md)** (LightX2V 4-step LoRA) | `minimax-h3` | Text or image to video, with sound | about 74 GB, converted on your PC (reads about 93 GB) | 4 | about 5.5 min | ✅ (v0.2.1) | ✅ (v0.2.1) |
| **[Wan2.2 5B](docs/examples/wan2.2-5B.md)** (4-step LoRA merged in) | `wan2.2-5B` | Text to video, image to video | 14.4 GB | 4 | about 3 min 40 s | ✅ (v0.2.4) | ✅ (v0.2.4) |

**Weights (BFP16)** is the download size. BFP16 is the block format the NPU uses.

**Image times** are for one 1024 × 1024 image on a Ryzen AI 9 HX 370 with Ubuntu, without model loading. MiniMax-H3-Image is the exception: its times are for a 2048 × 2048 image and include loading. **Video times** are for LTX-Video (text / image to video) and Wan2.2 at their default size and length, and for a 5.17 s MiniMax-H3 video at 576 × 768 on Windows. See [how we measure](https://jia1217.github.io/vigenflow/performance).

**Compared with AMD Ryzen AI Software 1.8** on the same PC: FLUX.2-klein-4B takes 7.7 s instead of about 10 s, and FLUX.1-schnell 18.2 s instead of about 23 s, with prompts up to twice as long. See the [full comparison](https://jia1217.github.io/vigenflow/performance#compared-with-amd-ryzen-ai-software-18).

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

To download another model, change the name after `--only`; the [model tables](https://jia1217.github.io/vigenflow/models) list them. Since v0.2.5, the command downloads nothing without `--only`.

### 3. Make an image

1. Choose a model you downloaded, such as **flux2-klein-4B**.
2. Enter a prompt, then choose an image size and any LoRA styles.
3. Click **Generate image**.

Press **Ctrl+C** in the terminal to stop VigenFlow.

**Upgrading?** Extract the new version beside your `all_model_weights` folder to keep your downloads. See [Upgrade](https://jia1217.github.io/vigenflow/upgrading).

### 🐳 Docker or Podman (Ubuntu)

You need only the NPU driver ([above](#-install-the-npu-driver-one-time)). Use Docker Engine or Podman on Linux; Docker Desktop and WSL2 can't see the NPU.

This command checks the driver, installs Docker if you have neither Docker nor Podman, asks which models to download, and starts VigenFlow:

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

Open **http://localhost:11283/**. Run the same command again to update VigenFlow or add models; your weights are kept.

The [Docker and Podman guide](https://jia1217.github.io/vigenflow/docker) covers the manual steps, Podman, Docker Compose, LoRA tokens and the API.

### Other ways to install

- **[Quick Install](https://jia1217.github.io/vigenflow/quick-install):** one command for Windows (PowerShell) or Ubuntu (Docker).
- **[ComfyUI nodes](https://github.com/jia1217/ComfyUI-vigenflow):** use VigenFlow in ComfyUI. Existing workflows can keep using their `-edit` model IDs.
- **[OpenWebUI](docs/openwebui.md) (optional):** connect it to VigenFlow's OpenAI-compatible API. Tested with Open WebUI v0.11.4.
- **[Beta 3 manual setup](docs/installation.md):** instructions for the older release packages.

---

## 💡 Using VigenFlow

- **Edit an image:** choose a model under **Generation**, click **Add reference** and describe the change.
- **Upscale an image:** choose a model under **Upscaling** and add an image. You don't need a prompt.
- **Make a video:** choose a model in the **Video** group and describe the video. You can also start from a first frame.
- **Free the memory after each request:** untick **Keep denoising weights loaded**. It is on by default so that the next image starts faster.

[Use Studio](https://jia1217.github.io/vigenflow/studio) also covers transparent images, LoRA styles, saved prompts and changing the port.

---

## 🎨 Gallery

These images were made on the NPU at **1024 × 1024**. Click one to see more examples and prompts, or open the **[full gallery](https://jia1217.github.io/vigenflow/gallery)**.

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

**Videos:** [v0.2 speed demo](https://www.youtube.com/watch?v=2mQH2Q0H6Nc&list=PLcZNuhm1Td94) · [Setup walkthrough with OpenWebUI Desktop](https://youtu.be/kZaqCE0LnRA?si=5h6zOFKBfm6EKJv9)

---

## 🔧 Troubleshooting

**Ubuntu: every model stops with `run.exe failed with exit code 134`?** The NPU driver built into some Linux kernels doesn't work with XRT 2.25. [Install the driver from the Lemonade PPA](#-install-the-npu-driver-one-time) and reboot.

See [Troubleshooting](https://jia1217.github.io/vigenflow/troubleshooting) for this and other problems.

---

## 🔜 Next Steps

- [ ] **VOSR2** image upscaling

Which model should come next? Vote in [issue #4](https://github.com/jia1217/vigenflow/issues/4).

---

## 🔓 Build on VigenFlow

The [template](template/README.md) folder has the full design of **FLUX.1-schnell**, **FLUX.2-klein-4B** (with editing) and **Z-Image-Turbo**. You can read, change and rebuild every layer:

| Layer | What you get |
| --- | --- |
| **Pipeline** | C++ code for the text encoder, denoiser and VAE |
| **Runtime** | Buffers, program launches and instructions for new image sizes |
| **[NPU arrays](template/npu_designs/README.md)** | Python designs that place the cores and move the data |
| **[NPU kernels](template/npu_designs/README.md)** | C++ code for each core, built with AMD's open-source Peano compiler |
| **Guides** | Each module of [FLUX.1](template/docs/flux1_schnell.md), [FLUX.2](template/docs/flux2_klein_4B.md) and [Z-Image](template/docs/z_image_turbo.md), linked to its C++ code, array and kernel |

**Bring your own model.** Many image and video models are diffusion transformers (DiTs) made of the same parts: matrix products, attention and a VAE. The template has working NPU designs for them, so you don't start from zero. [Add your own model](template/docs/add_a_model.md) shows the steps, with Z-Image-Turbo as the example.

**Help make it more useful:** port a model, speed up a kernel, test another Ryzen AI processor or improve the guides. Ask questions on [Discord](https://discord.gg/87DnMjsccu).

The [Build on VigenFlow](https://jia1217.github.io/vigenflow/develop) page is a short introduction. The source runs on Ubuntu. The other models currently come as ready-to-run programs.

---

## 🤝 Contributing

Bug reports, ideas, code, documentation and hardware tests are all welcome. Open an [issue](https://github.com/jia1217/vigenflow/issues) or a [pull request](https://github.com/jia1217/vigenflow/pulls).

To change the source, start with the [contributing guide](template/CONTRIBUTING.md).

Thank you to everyone who contributes! Special thanks to [@olwaht](https://github.com/olwaht), who designed the Vigen Studio web UI and its multi-reference editing.

---

## 📚 Citation and Acknowledgement

Our paper explains how VigenFlow works: **[VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs](https://arxiv.org/abs/2612.45582)**. [Differences from the paper](template/docs/paper.md) shows where each design is in the source. If you use VigenFlow in research, publications or benchmarks, please cite the paper:

```bibtex
@misc{zhang2026vigenflow,
  title         = {{VigenFlow}: A Full-Stack {DiT} Framework for {Ryzen AI} {NPUs}},
  author        = {Yazhe Zhang and Shouyu Du and Zhenyu Xu and Miaoxiang Yu and Dingjiang Yan and Zhiheng Ni and Qing Yang and Tao Wei},
  year          = {2026},
  eprint        = {2612.45582},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.45582}
}
```

To cite the software itself, for example in projects built on its code, use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff). Include the version or commit you used. If its implementation or design ideas help your work, we'd appreciate an acknowledgement and a link.

If your project or product uses VigenFlow, please add this to its README, project page or product:

```markdown
Powered by [VigenFlow](https://github.com/jia1217/vigenflow)
```

---

## 📄 License

VigenFlow's source code uses the [Apache License 2.0](LICENSE). **Model weights and LoRAs have their own licenses**, including the BFP16 weights; see [MODEL_LICENSES.md](MODEL_LICENSES.md). Third-party libraries are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and those of the template in [its own list](template/THIRD_PARTY_NOTICES.md).

### Model licenses

Check [MODEL_LICENSES.md](MODEL_LICENSES.md) before using a model commercially. The downloader asks you to accept the terms for the following seven models.

- **FLUX.3 image klein:** non-commercial use. You can use generated images commercially only if you and your affiliates have less than USD 5 million in annual revenue. See the [FLUX Kommunity License](https://bfl.ai/licensing).
- **Ideogram 4.6 dev** uses the [Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL). See section 2 for the US$1 million annual revenue threshold, affiliate rules and restrictions on commercial model services.
- **Krea 2 Turbo:** limited commercial use. See the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing).
- **Qwen Image 2.1 Turbo:** research and evaluation only. Commercial use needs a separate license.
- **MiniMax-H3:** no rights in the United States, the EU, the UK or South Korea unless MiniMax grants you a license. Elsewhere, its Acceptable Use Policy applies, commercial products must show "MiniMax H3", and more than US$20 million in revenue needs MiniMax's written permission. See the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE).
- **MiniMax-H3-Image:** no rights in the United States, the EU, the UK or South Korea unless MiniMax grants you a license. Elsewhere, you need its written authorization above US$1 million in yearly revenue, or to offer the model as a hosted service. See the [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE).
- **LTX-Video 2B:** companies with US$10 million or more in annual revenue need a separate agreement with Lightricks for commercial use. See the [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt).

The other models use Apache-2.0 or MIT.
