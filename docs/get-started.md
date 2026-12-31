# Get started

This page installs the VigenFlow package and makes a first image with FLUX.2-klein-4B, the fastest image model.

Prefer one command? Use [Quick install](quick-install.md) on Windows or Ubuntu, or the [Docker and Podman guide](docker.md) on Ubuntu. For ComfyUI, see the [VigenFlow nodes](https://github.com/jia1217/ComfyUI-vigenflow).

## Check your PC

- **Processor:** AMD Ryzen AI 300 series with an XDNA 2 NPU and AVX-512. VigenFlow is tested on the Ryzen AI 9 HX 370. Other processors may need different NPU files.
- **System:** Windows x64 or Ubuntu 24.04 x86_64.
- **Disk space:** enough for the [models you want](models.md), plus up to 10 GB while they download. FLUX.2-klein-4B is 8.6 GB.

## Install the NPU driver

You do this once.

### Windows

Install the NPU driver from [AMD's driver page](https://www.amd.com/en/support/download/drivers.html), then restart. **NPU Compute Accelerator Device** should appear in Device Manager.

### Ubuntu

Install the driver and XRT from the [Lemonade PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable), then reboot:

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms libxrt-npu2 libxrt-utils libboost-program-options1.83.0
sudo reboot
```

After the reboot, `xrt-smi examine` should list the NPU.

## Download VigenFlow

Download the v0.2.5 package for your system and extract it:

**[Download for Windows (v0.2.5)](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip)** · **[Download for Ubuntu (v0.2.5)](https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip)**

Already have an older version? See [Upgrade](upgrading.md).

## Download a model and start VigenFlow

Open a terminal in the extracted folder and run:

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

Then open Studio, the web UI, in your browser:

| System | Address |
| --- | --- |
| Windows | **http://127.0.0.1:11283/** |
| Ubuntu | **http://127.0.0.1:11285/** |

::: tip Use `--only` to choose a model
Since v0.2.5, the command downloads nothing without it. To get several models, separate the names with commas: `--only flux2_klein_4B,z_image_turbo`. The [model tables](models.md) list the name for each one.
:::

## Make an image

1. Choose a model you downloaded, such as **flux2-klein-4B**.
2. Enter a prompt, then choose an image size and any LoRA styles.
3. Click **Generate image**.

Press **Ctrl+C** in the terminal to stop VigenFlow.

## Keep the weights in another folder

By default, the weights go in an `all_model_weights` folder next to the extracted VigenFlow folder. Since v0.2.5, you can put them anywhere, for example on a larger drive. Open `prepare/prepare_models.jsonc` and change `weights_root`:

```json
"weights_root": "/data/vigenflow_weights",
```

On Windows, write the path with `/`, for example `"D:/vigenflow_weights"`. The downloader and VigenFlow both use this folder, for all models. Weights you already have are not moved: move the model folders there yourself.

To use another folder for one run only, pass it to both programs. The downloader's option has an underscore and the server's has a hyphen:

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

## Next

- [Use Studio](studio.md): edit, upscale, make videos and add LoRA styles.
- [Models](models.md): compare sizes, speeds and licenses.
- [Troubleshooting](troubleshooting.md): if something didn't work.
- [Build on VigenFlow](develop.md): read the source of three models or add your own.
