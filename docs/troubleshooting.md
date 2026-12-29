# Troubleshooting

Find the message or problem you see. If nothing here helps, [report it](#report-a-problem).

| What you see | Go to |
| --- | --- |
| Not sure if the NPU works | [Check the NPU](#check-the-npu) |
| `run.exe failed with exit code 134` | [Exit code 134](#exit-code-134-for-every-model) |
| `Illegal instruction` or exit code 132 | [Exit code 132](#illegal-instruction-or-exit-code-132) |
| `Cannot allocate memory` or a buffer object error | [Locked memory](#cannot-allocate-memory-on-ubuntu) |
| Studio doesn't open | [Address and port](#studio-doesnt-open) |
| `no model selected`, or the downloader fetches too many models | [Name the models](#the-downloader-fetches-nothing-or-too-many-models) |
| `The weights of ... are not installed` | [Weights folder](#the-weights-are-not-installed) |
| A LoRA style doesn't download | [LoRA downloads](#a-lora-style-doesnt-download) |
| Videos aren't saved on Ubuntu | [ffmpeg](#videos-arent-saved-on-ubuntu) |
| Memory stays in use after an image | [Free memory](#memory-stays-in-use-after-an-image) |
| A Docker or Podman message | [Docker and Podman](#docker-and-podman) |

## Check the NPU

**Windows:** open Device Manager and look for **NPU Compute Accelerator Device**. If it is missing, [install the driver](get-started.md#install-the-npu-driver) and restart.

**Ubuntu:** run both commands. The first should list the device, and the second should list the NPU.

```bash
ls -l /dev/accel/accel0
xrt-smi examine
```

If either fails, [install the driver](get-started.md#install-the-npu-driver) and reboot.

## Exit code 134 for every model

On Ubuntu, `vgf-serve` prints `run.exe failed with exit code 134`, and `sudo dmesg` shows lines like these:

```text
Message callback ret -22
Channel in bad state
```

**Cause:** the AMD XDNA driver built into some Linux kernels rejects the messages that XRT 2.25 sends to the NPU. This was reported on kernel `7.0.0-38`.

**Fix:** install the driver from the Lemonade PPA and reboot. The `amdxdna-dkms` package builds the driver for your kernel, and it is loaded instead of the built-in one:

```bash
sudo add-apt-repository ppa:lemonade-team/stable
sudo apt update
sudo apt install amdxdna-dkms
sudo reboot
```

**Check:** `modinfo -n amdxdna` should print a path that contains `updates/dkms`, and `xrt-smi examine` should list the NPU.

With Docker or Podman, do this on the host, not in the container.

## Illegal instruction, or exit code 132

The model workers need a processor with AVX-512, such as the Ryzen AI 300 series. See [Check your PC](get-started.md#check-your-pc).

## Cannot allocate memory on Ubuntu

Errors that mention allocating a buffer object, or `Cannot allocate memory`, mean that the locked-memory limit is too low.

- **Ubuntu package or rootless Podman:** run `ulimit -l`. If it prints a small number, such as 8192, raise it in `/etc/security/limits.d/` and log in again.
- **Docker:** add `--ulimit memlock=-1:-1` to the `docker run` command.

## Studio doesn't open

Check that VigenFlow is still running in its terminal, and that you use the right port:

| Install | Address |
| --- | --- |
| Windows package | http://127.0.0.1:11283/ |
| Ubuntu package | http://127.0.0.1:11285/ |
| Docker or Podman | http://localhost:11283/ |

To use another port, see [Prompts, saved images and port](studio.md#prompts-saved-images-and-port).

## The downloader fetches nothing, or too many models

Name the models you want, for example `--only flux2_klein_4B`. Without `--only`, v0.2.5 stops with `no model selected`, and v0.2.4 and older download every enabled model. In v0.2.5, you can also set `"enabled": true` for your models in `prepare/prepare_models.jsonc`; then the command without `--only` downloads those. The [model tables](models.md) list the names.

## The weights are not installed

The message names the folder that VigenFlow looked in.

- **The model isn't there yet:** run the command in the message.
- **You keep the weights in another folder:** set `weights_root` in `prepare/prepare_models.jsonc`. See [Keep the weights in another folder](get-started.md#keep-the-weights-in-another-folder). In v0.2.4 and older, only the downloader reads this setting, so upgrade first.

## A LoRA style doesn't download

Most Civitai LoRAs need an API key.

- **Windows or Ubuntu package:** put it in the `"civitai_token"` field of `server_running/exe_models/<model>/loras.jsonc`. Remove it before you share the file.
- **Docker:** start the container with `-e CIVITAI_TOKEN=<your key>`. See [LoRA styles](docker.md#lora-styles).

## Videos aren't saved on Ubuntu

LTX-Video, MiniMax-H3 and Wan2.2 need `ffmpeg` to save the MP4. `start.sh` offers to install it, or run:

```bash
sudo apt install ffmpeg
```

## Memory stays in use after an image

VigenFlow keeps the model loaded so that the next image starts faster. To free the memory after every request, untick **Keep denoising weights loaded**. See [Speed and memory](studio.md#speed-and-memory).

## Docker and Podman

The Docker guide covers these messages:

- [`No NPU in this container: /dev/accel/accel0 is missing`](docker.md#no-npu-in-this-container-devaccelaccel0-is-missing)
- [`Nothing is mounted at /opt/vigenflow/all_model_weights`](docker.md#nothing-is-mounted-at-optvigenflowall_model_weights)

Docker Desktop and WSL2 can't see the NPU. Use Docker Engine or Podman on Linux.

## Report a problem

Search the [open issues](https://github.com/jia1217/vigenflow/issues) first. If yours is new, open an issue with:

- your VigenFlow version, and how you installed it;
- your processor, and your Windows or Ubuntu version;
- the model, size and steps you used;
- the error lines from the terminal, or from `docker logs vigenflow`.

You can also ask on [Discord](https://discord.gg/87DnMjsccu).
