# Run VigenFlow with Docker or Podman

The image holds the [v0.2.1 Ubuntu package](https://github.com/jia1217/vigenflow/releases/tag/v0.2.1):
`vgf-serve` with its built-in browser UI, the ten image model workers, the SeedVR2-3B upscaler, the LTX-Video 2B
and MiniMax H3 video workers, their NPU files, the weight downloader, the XRT runtime they need, and `ffmpeg`, which
the video workers use to write their MP4 (MiniMax H3 with sound). On the host you need only the NPU driver and a container
engine. The model weights and LoRAs stay outside the image, in a volume that you fill once.

## Quick start

On a Ryzen AI 300-series laptop with Ubuntu 24.04, one command sets everything up:

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

The installer:

1. Checks for the NPU driver. If it is missing, the installer offers to install it; reboot then, and
   run the same command again.
2. Installs Docker if neither Docker nor Podman is installed.
3. Asks which models to download. Press Enter for FLUX.2-klein-4B (8 GB), the fastest,
   or choose **5** for Qwen Image 2.1 Turbo text-to-image and editing (one shared 19.6 GB download).
   Choose **6** for FLUX.3 image klein text-to-image and editing (one shared 11.4 GB download),
   **7** for the SeedVR2-3B upscaler (4.7 GB), **8** for MOSS-Image-SFT text-to-image (16 GB;
   its default LoRA adds 1.2 GB on first use), **9** for LTX-Video 2B text-to-video and image-to-video (20.0 GB; asks you to accept its license), or
   **10** for MiniMax H3 text-to-video and image-to-video with sound (about 69 GB, converted on your computer;
   needs about 80 GB free while converting; asks you to accept its license, see below).
4. Starts VigenFlow and prints the address to open, **http://localhost:11283/**.

In the browser UI, pick a model you downloaded, type a prompt and generate. The image size and the
LoRA styles are on the same page, and the editing models take reference images. SeedVR2-3B is in
the Editing group: give it an image and pick the square output size. LTX-Video 2B is in the Video
group: describe the video, pick its size and length, and it makes an MP4. To start the video from
an image, add it under **First frame (optional)**. MiniMax H3 is in the same group; it also takes an
optional **Last frame**, and **Sound** and **Music** boxes describe its soundtrack.

Run the same command again to update VigenFlow, update the weights or add models. To run it without
questions, set the models on `bash`, for example
`curl -fsSL .../install.sh | VIGENFLOW_MODELS=flux2_klein_4B,z_image_turbo bash`; the other settings
are listed at the top of [`docker/install.sh`](../docker/install.sh).

`VIGENFLOW_MODELS=qwen_image_2_1_turbo` selects both Qwen tasks, and `flux3_image_klein` both FLUX.3
tasks; `VIGENFLOW_MODELS=all` selects all ten weight sets, including `seedvr2`, `moss_image_sft`,
`ltx_video_2B` and `minimax_h3`. For unattended
downloads, `VIGENFLOW_ACCEPT_QWEN_LICENSE=yes` accepts Qwen's terms,
`VIGENFLOW_ACCEPT_KREA_LICENSE=yes` accepts Krea's terms, `VIGENFLOW_ACCEPT_FLUX3_LICENSE=yes`
accepts the FLUX.3 terms (FLUX Kommunity License) and `VIGENFLOW_ACCEPT_LTX_LICENSE=yes` accepts the
LTX-Video terms (LTXV Open Weights License 0.X), and `VIGENFLOW_ACCEPT_MINIMAX_H3_LICENSE=yes` accepts
the MiniMax H3 Community License. Each setting applies only to its own
model. Without these settings, the downloader asks on a terminal and skips a model requiring
acceptance when there is no terminal.

VigenFlow does not redistribute the MiniMax H3 weights: `minimax_h3` downloads the official files from
Hugging Face and converts them in the container, into the weights volume. The MiniMax H3 Community License
grants no rights in the United States, the EU, the UK or South Korea; if you are there, apply to MiniMax
for a license first: <https://platform.minimax.io/h3-license>.


### Updating from Beta 9

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused, and the Beta 9 models need no new download.
v0.2.1 adds MiniMax H3: to use it, choose **10** (or `VIGENFLOW_MODELS=minimax_h3`) together with the
models you already have.

### Updating from Beta 8

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused. Beta 9 adds image to video to LTX-Video 2B,
which needs a new LTX-Video download (20.0 GB, Beta 8's was 18.6 GB): if you use LTX-Video, choose
**9** (or `VIGENFLOW_MODELS=ltx_video_2B`) together with the models you already have, and the
downloader replaces the Beta 8 LTX-Video weights.

### Updating from Beta 7

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused. Since Beta 8, the image models keep their
denoising weights loaded between images, so the next image with the same model and size starts
faster; untick **Keep denoising weights loaded** in the browser UI to free that memory after each
image. To add LTX-Video 2B, choose **9** (or `VIGENFLOW_MODELS=ltx_video_2B`) together with the
models you already have. When the installer runs `prepare` for FLUX.2, Krea 2 or Z-Image, the
downloader also writes text-encoder files that load faster.

### Updating from Beta 6

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused. We recommend updating if you use
FLUX.1-schnell, because Beta 6 can sometimes make a different image from the same seed. To add
MOSS-Image-SFT, choose **8** (or `VIGENFLOW_MODELS=moss_image_sft`) together with the models you
already have.

### Updating from Beta 5

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused. To add FLUX.3 image klein, choose **6** (or
`VIGENFLOW_MODELS=flux3_image_klein`) together with the models you already have. In the menu,
SeedVR2-3B is now **7**.

### Updating from Beta 4

Run the installer again. It pulls the v0.2.1 image and restarts the `vigenflow` container; your
weights in the `vigenflow-weights` volume are reused, and the weight paths have not changed. To add
the SeedVR2-3B upscaler, choose **7** (or `VIGENFLOW_MODELS=seedvr2`) together with the models you
already have.

### Updating from Beta 3

Run the installer again. It pulls the new image and restarts the `vigenflow` container. Your
downloaded weights stay in the `vigenflow-weights` volume and are reused. Use the built-in UI at
http://localhost:11283/ from now on: the Docker install no longer starts OpenWebUI. The installer
leaves the OpenWebUI container of the Beta 3 install (`vigenflow-webui`) as it is and prints the
commands that remove it and its chats. The OpenAI-compatible API is still at
`http://127.0.0.1:11283/v1`.

The rest of this page does the same steps by hand.

## Requirements

- An AMD Ryzen AI 300-series processor with an XDNA 2 NPU, as for the release packages. The model
  workers use AVX-512, which these processors have.
- A Linux host with the AMD XDNA driver. Install `amdxdna-dkms` from the
  [Lemonade PPA](https://launchpad.net/~lemonade-team/+archive/ubuntu/stable) (Ubuntu), then reboot:

  ```bash
  sudo add-apt-repository ppa:lemonade-team/stable
  sudo apt update
  sudo apt install amdxdna-dkms
  sudo reboot
  ```

  The host does not need XRT; the image has its own copy. Check that the NPU is there with
  `ls -l /dev/accel/accel0`.
- Docker Engine, or Podman. Docker Desktop does not work: it runs containers in a virtual machine
  that cannot see the NPU.
- About 212 GB of disk space for all ten weight sets (MiniMax H3 needs about 80 GB free while it is converted), 1.2 GB for each MOSS LoRA, plus up to 10 GB while they download. Qwen
  alone needs about 19.6 GB and serves both tasks.

## Get the image

Pull the published image:

```bash
docker pull ghcr.io/jia1217/vigenflow:latest
```

`ghcr.io/jia1217/vigenflow:0.2.1` is the same image under its version.

Or build it yourself from a checkout of this repository:

```bash
docker build -f docker/Dockerfile -t ghcr.io/jia1217/vigenflow:latest .
```

The build downloads the v0.2.1 Ubuntu release zip, checks its sha256, and lays out the package
as it is in the zip. It then checks the package's file hashes and the runtime libraries of every
program. When the build machine has AVX-512, it also starts every worker with `--help`. It needs no
NPU.

## Download the model weights (one time)

The weights go into a named volume, `vigenflow-weights`:

```bash
docker run --rm -it \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  ghcr.io/jia1217/vigenflow:latest prepare
```

`prepare` runs `prepare_base.exe` and takes the same options. Bare `prepare` downloads all eight
image and upscaler weight sets (about 118 GB); `prepare --only flux2_klein_4B,z_image_turbo` downloads only some. The
model names are `flux1_schnell`, `flux2_klein_4B`, `z_image_turbo`, `krea2_turbo`,
`qwen_image_2_1_turbo`, `flux3_image_klein`, `moss_image_sft`, `seedvr2` (the SeedVR2-3B upscaler)
and `ltx_video_2B`. LTX-Video is an opt-in download: only `prepare --only ltx_video_2B` gets it (20.0 GB). The editing
models use the FLUX.2, Qwen and FLUX.3 weights.

Keep `-it`: before it downloads Krea 2 Turbo, Qwen, FLUX.3 or LTX-Video, `prepare` shows that model's
license terms and waits for you to type `I agree`. To accept the terms for all
models selected in that invocation without a prompt, add `--accept_license`.

Run the same command again at any time to update the weights; it downloads only the models that
changed.

If you already downloaded the weights with a release package, use that folder instead of the volume:
replace `-v vigenflow-weights:...` with `-v /path/to/all_model_weights:/opt/vigenflow/all_model_weights`
here and in the commands below.

## Start the server

```bash
docker run -d --name vigenflow \
  --device /dev/accel \
  --ulimit memlock=-1:-1 \
  -p 127.0.0.1:11283:11283 \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  --restart unless-stopped \
  ghcr.io/jia1217/vigenflow:latest
```

Then open **http://localhost:11283/**.

- `--device /dev/accel` gives the container the NPU.
- `--ulimit memlock=-1:-1` lets XRT lock the memory of the NPU buffers. Docker's default limit, often
  8 MB, is too low.
- `-p 127.0.0.1:11283:11283` makes the server reachable from this machine only. `vgf-serve` has no
  authentication, so publish it on other addresses only on a network you trust.

Server options go after the image name, as for `vgf-serve`. For example, if you did not download
Z-Image-Turbo, the default model, choose another default:

```bash
docker run ... ghcr.io/jia1217/vigenflow:latest --model flux2-klein-4B
```

Run `docker run --rm ghcr.io/jia1217/vigenflow:latest --help` to see all the options.

Follow the server log with `docker logs -f vigenflow`, and stop the server with `docker stop vigenflow`.
The log shows the timings of each image or video.

### LoRA styles

Each model's styles are listed in the browser UI. A style's weights download the first time you use
it, into `<model>/loras/` in the weights volume, so they are kept across updates. Most Civitai
downloads need a [Civitai API key](https://civitai.com/user/account): pass it to the container with
`-e CIVITAI_TOKEN=<your key>` (and `-e HF_TOKEN=<token>` for gated Hugging Face LoRAs). The installer
passes `CIVITAI_TOKEN` and `HF_TOKEN` on when they are set:

```bash
curl -fsSL .../install.sh | CIVITAI_TOKEN=<your key> bash
```

The style lists are the package's `loras.jsonc` files, one per worker, in
`/opt/vigenflow/app/server_running/exe_models/<worker>/` in the container. To add or remove styles,
copy a list out, edit it, and mount your copy over it:

```bash
docker cp vigenflow:/opt/vigenflow/app/server_running/exe_models/flux1_schnell/loras.jsonc .
# edit loras.jsonc, then add this to the docker run command and start a new container:
#   -v "$PWD/loras.jsonc:/opt/vigenflow/app/server_running/exe_models/flux1_schnell/loras.jsonc"
```

Edits to a mounted list show up after a browser refresh, without a restart.

### Check the API

```bash
curl http://127.0.0.1:11283/v1/models

curl http://127.0.0.1:11283/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"model": "flux2-klein-4B", "prompt": "a red fox sitting in fresh snow, photo", "response_format": "b64_json"}' \
  | python3 -c 'import sys, json, base64; open("fox.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

The second command writes `fox.png` after about as long as the README's model table lists for the
model.

Qwen text-to-image and editing go through the same server. With the Qwen weights downloaded
(`prepare --only qwen_image_2_1_turbo`), generate and then edit a PNG:

```bash
curl -fS http://127.0.0.1:11283/v1/images/generations \
  -H 'Content-Type: application/json' -H 'Accept: image/png' \
  -d '{"model":"qwen-image-2.1-turbo","prompt":"a red fox in snow"}' -o generated.png
curl -fS http://127.0.0.1:11283/v1/images/edits \
  -H 'Accept: image/png' -F model=qwen-image-2.1-turbo-edit \
  -F 'prompt=make it night time' -F image=@generated.png -o edited.png
```

With the LTX-Video weights downloaded (`prepare --only ltx_video_2B`), make a 2-second MP4
(about 19 s at 768 × 512):

```bash
curl -fS http://127.0.0.1:11283/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"ltx-video-2B","prompt":"a penguin walking on the beach","size":"768x512","seconds":2,"response_format":"b64_json"}' \
  | python3 -c 'import sys, json, base64; open("penguin.mp4", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

### Podman

The same commands work with `podman` in place of `docker`. When Podman runs without root, it cannot
raise the locked-memory limit above your own, so keep your limit instead, and keep your groups so the
container can open the NPU:

```bash
podman run -d --name vigenflow \
  --device /dev/accel \
  --ulimit host \
  --group-add keep-groups \
  -p 127.0.0.1:11283:11283 \
  -v vigenflow-weights:/opt/vigenflow/all_model_weights \
  ghcr.io/jia1217/vigenflow:latest
```

Your own limit is what `vgf-serve` gets when you run the release package directly. If `ulimit -l`
prints a small number, such as 8192, raise it in `/etc/security/limits.d/` and log in again. On
Fedora and other systems with SELinux, add `:Z` to a host-folder mount
(`-v /path/to/all_model_weights:/opt/vigenflow/all_model_weights:Z`).

## Docker Compose

[`docker/compose.yaml`](../docker/compose.yaml) starts the server with the options above. Run these
from the repository root:

```bash
docker compose -f docker/compose.yaml run --rm vigenflow prepare    # once
docker compose -f docker/compose.yaml up -d
```

Then open http://localhost:11283/. Compose passes `CIVITAI_TOKEN` and `HF_TOKEN` from your shell
to the server. To build the image instead of pulling it, run
`docker compose -f docker/compose.yaml build` first.

For Qwen only, select its weights and server default explicitly:

```bash
docker compose -f docker/compose.yaml run --rm vigenflow prepare --only qwen_image_2_1_turbo
VIGENFLOW_MODEL=qwen-image-2.1-turbo docker compose -f docker/compose.yaml up -d
```

## Troubleshooting

### `No NPU in this container: /dev/accel/accel0 is missing`

Start the container with `--device /dev/accel`. If the host has no `/dev/accel/accel0` either,
the AMD XDNA driver is not loaded: install `amdxdna-dkms` as in [Requirements](#requirements)
and reboot.

### Every image fails with `run.exe failed with exit code 134`

Look at `sudo dmesg` on the host. Lines such as `Message callback ret -22` or `Channel in bad state`
mean that the host's NPU driver does not work with the XRT in the image: the driver built into some
kernels does not work with XRT 2.25. Install `amdxdna-dkms` from the Lemonade PPA on the host, as in
[Requirements](#requirements), and keep it updated, because the image always has the PPA's latest XRT.

Errors that mention allocating a buffer object, or `Cannot allocate memory`, mean that the
locked-memory limit is too low: add `--ulimit memlock=-1:-1` (Docker) or raise your own limit
(rootless Podman).

### `Illegal instruction`, or exit code 132

The model workers need a CPU with AVX-512, such as the Ryzen AI 300 series.

### A LoRA style fails to download

Most Civitai LoRAs need an API key: start the container with `-e CIVITAI_TOKEN=<your key>`, as in
[LoRA styles](#lora-styles).

### `Nothing is mounted at /opt/vigenflow/all_model_weights`

`prepare` refuses to download into the container itself, because the weights would be lost when the
container is removed. Add the `-v` option shown above.

## Third-party software in the image

VigenFlow's own code is under the Apache License 2.0. The rest of the image comes unmodified from
Ubuntu 24.04 packages: the base system, `ffmpeg` and the libraries it needs, and XRT (`libxrt-npu2`)
from the Lemonade team's PPA. Each keeps its own license, and its copyright file is in
`/usr/share/doc/<package>/copyright` in the image. FFmpeg is Ubuntu's build, under the GNU General
Public License version 2 or later; the video workers run it as a separate program.

`/opt/vigenflow/third_party/` in the image has a short notice (`README.txt`) and `packages.tsv`, which
lists every installed package with its version and the source package and version it was built from:

```bash
docker run --rm --entrypoint cat ghcr.io/jia1217/vigenflow:latest /opt/vigenflow/third_party/packages.tsv
```

The source of each package is available from Ubuntu for that exact version, with
`apt-get source <source package>=<source version>` or at
`https://launchpad.net/ubuntu/+source/<source package>/<source version>`. For at least three years
after an image is published, we will also provide the complete corresponding source of its GPL and
LGPL packages on request, for no more than the cost of the transfer: open an
[issue](https://github.com/jia1217/vigenflow/issues) and name the image tag.

## For maintainers: publishing the image

[`docker/Dockerfile`](../docker/Dockerfile) builds the image from a published Ubuntu release zip,
which it pins with two build arguments, `VIGENFLOW_VERSION` and `PACKAGE_SHA256`. For a new
release, set both. The asset's digest comes from the GitHub API without downloading it:

```bash
gh api repos/jia1217/vigenflow/releases/tags/v<version> --jq '.assets[] | "\(.name) \(.digest)"'
```

[`.github/workflows/docker-server.yml`](../.github/workflows/docker-server.yml) builds the image on
pull requests that change the Docker files, and pushes it to `ghcr.io/<owner>/vigenflow` when a `v*`
tag is pushed or the workflow is run by hand. It is published under the `VIGENFLOW_VERSION` it holds
(for example `0.2.0-beta.8`) and as `latest`. Every build that is not cached downloads the release
zip, which adds one to that asset's download count.

Before publishing, CI checks installer selection and license handling, builds the
image, then starts its server without NPU inference to verify health, the browser UI, all thirteen
model IDs, `ffmpeg` with H.264, the third-party notice and package list, entrypoint options and package checksums. The same checks can be run
locally:

```bash
python3 docker/tests/test_install.py
python3 docker/tests/check_image.py ghcr.io/jia1217/vigenflow:latest
```

The image check needs Docker access but no model weights or NPU. Pass
`--engine 'sudo docker'` or `--engine podman` when needed. GitHub's runners do not always have
AVX-512; on those, the image build and the image check skip starting the workers. Actual image
generation and editing still require testing on the supported NPU.

A new GHCR package is private. After the first push, open the package's settings on GitHub and set
its visibility to public, so that `docker pull` works without logging in.
