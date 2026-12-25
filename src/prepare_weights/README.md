# prepare_base.exe

`prepare_base.exe` downloads the pre-packed NPU weights of every model from Hugging Face and unpacks them
into the folders the model workers read (`all_model_weights/<id>`). It is the `prepare/` tool of the
release package; public repositories need no Hugging Face login, and no BF16 → BFP16 conversion is needed.

## Build and run (Ubuntu)

```bash
sudo apt install g++-13 nlohmann-json3-dev curl
bash build_ubuntu.sh               # -> prepare_base.exe
./prepare_base.exe                 # download + unpack all enabled models into ../../all_model_weights/<id>
./prepare_base.exe --only flux2_klein_4B --weights_root /some/dir
./prepare_base.exe --help          # all options
```

## Build and run (Windows)

```powershell
vcpkg install nlohmann-json:x64-windows
.\build_windows.bat --test   # builds the x64 executable, copies the catalog, runs the local tests
.\vigenflow_win\prepare_base.exe --config prepare_models.jsonc --only flux2_klein_4B

# Qwen's shared text-to-image and image-edit weights:
.\vigenflow_win\prepare_base.exe --only qwen_image_2_1_turbo --weights_root C:\VigenFlow\all_model_weights
```

`build_windows.bat` uses MSVC (it finds Visual Studio with `vswhere`) and `nlohmann/json.hpp` from vcpkg
(`VCPKG_ROOT`, default `C:\dev\vcpkg`). It initializes the x64 toolchain even when started from an x86
Developer Command Prompt and refreshes `vigenflow_win\prepare_models.jsonc` from the current catalog,
including the opt-in SeedVR2 and LTX-Video entries. `--test` needs Python 3.9 or newer; omit it to build without Python.
The exe has the C runtime linked in, so in the package it needs only
`prepare_models.jsonc` beside it (`prepare\`). It starts Windows' own `curl.exe` (Windows 10 1803 and later)
directly, not through `cmd.exe`, so paths with spaces, `&` or `%` work. Its UTF-8 process manifest also
supports non-English user folders, model directories and packed filenames. Its manifest allows paths longer
than 260 characters where `LongPathsEnabled` is set in the registry; without that, the download cache names
each commit by 12 hex digits instead of 40 to keep its paths short.

The copied catalog is ready for the release package's `prepare\` folder. Its `weights_root` remains
relative to the catalog: for local development use `--config prepare_models.jsonc` as above to retain
the source catalog's default location, or pass `--weights_root` to select your existing shared weights.
Both Qwen hosts use the resulting `all_model_weights\qwen_image_2_1_turbo` directory as `-w`.

## Check

```bash
python3 tests/test_prepare_base.py ./prepare_base.exe              # Ubuntu
python tests\test_prepare_base.py vigenflow_win\prepare_base.exe   # Windows
```

The check runs the real tool against a local fake Hugging Face server (no network, models or login):
packing, a resumed multi-shard download with parallel byte ranges, a byte-exact unpack, cleanup,
Unicode paths and packed filenames, config found from the exe's folder, Krea, Qwen, FLUX.3 and Ideogram license
prompts, Qwen's five-stage package and notices, FLUX.3's and Ideogram's notices, SeedVR2's opt-in download without a prompt,
disabled-model selection, the LTX-Video license prompt and Beta 8 upgrade, rejection of missing notices,
and the one-run-per-weights-root lock. The MiniMax H3 conversion is not covered (it needs the real checkpoints);
it was checked by converting the official files and comparing all 2635 output files byte for byte with the
weights the v0.2.1 worker was tested on.

`curl` (8.3 or newer) does the downloads. Paths do not depend on the current directory:
`prepare_models.jsonc` is read from next to `prepare_base.exe`, and its `"weights_root"` is relative to that
file. In the release package this folder is `prepare/`, so `../../all_model_weights` is the folder next to
the package, the one `server_running/vgf-serve` reads. `--config` / `--weights_root` on the command line are
relative to the current directory as usual.

## Models

| Model ID / local folder | Packed repository | Size |
|---|---|---:|
| `flux1_schnell` | [Kelsey1217/FLUX.1-schnell-NPU-BFP16](https://huggingface.co/Kelsey1217/FLUX.1-schnell-NPU-BFP16) | 27 GB |
| `flux2_klein_4B` | [Kelsey1217/FLUX.2-klein-4B-NPU-BFP16](https://huggingface.co/Kelsey1217/FLUX.2-klein-4B-NPU-BFP16) | 8 GB |
| `krea2_turbo` | [Kelsey1217/Krea-2-Turbo-NPU-BFP16](https://huggingface.co/Kelsey1217/Krea-2-Turbo-NPU-BFP16) | 19 GB |
| `z_image_turbo` | [Kelsey1217/Z-Image-Turbo-NPU-BFP16](https://huggingface.co/Kelsey1217/Z-Image-Turbo-NPU-BFP16) | 12 GB |
| `qwen_image_2_1_turbo` | [Kelsey1217/Qwen-Image-2.1-Turbo-NPU-BFP16](https://huggingface.co/Kelsey1217/Qwen-Image-2.1-Turbo-NPU-BFP16) | 19.59 GB / 18.24 GiB |
| `flux3_image_klein` | [Kelsey1217/FLUX.3-image-klein-NPU-BFP16](https://huggingface.co/Kelsey1217/FLUX.3-image-klein-NPU-BFP16) | 11.4 GB |
| `moss_image_sft` | [Kelsey1217/MOSS-Image-SFT-NPU-BFP16](https://huggingface.co/Kelsey1217/MOSS-Image-SFT-NPU-BFP16) | 16 GB |
| `ideogram_4_6_dev` | [Kelsey1217/Ideogram-4.6-dev-NPU-BFP16](https://huggingface.co/Kelsey1217/Ideogram-4.6-dev-NPU-BFP16) | 20.4 GB / 19.0 GiB |
| `seedvr2` (opt-in) | [Kelsey1217/SeedVR2-3B-NPU-BFP16](https://huggingface.co/Kelsey1217/SeedVR2-3B-NPU-BFP16) | 4.72 GB / 4.39 GiB |
| `kandinsky_image_sr` (opt-in) | [Kelsey1217/Kandinsky-ImageSR-2.0-NPU-BFP16](https://huggingface.co/Kelsey1217/Kandinsky-ImageSR-2.0-NPU-BFP16) | 5.33 GB / 4.97 GiB |
| `ming_image_0_2` (opt-in) | [Kelsey1217/Ming-Image-0.2-Design-NPU-BFP16](https://huggingface.co/Kelsey1217/Ming-Image-0.2-Design-NPU-BFP16) | 22.5 GB / 21.0 GiB |
| `wan2_2_5B` (opt-in) | [Kelsey1217/Wan2.2-TI2V-5B-NPU-BFP16](https://huggingface.co/Kelsey1217/Wan2.2-TI2V-5B-NPU-BFP16) | 14.4 GB / 13.4 GiB |
| `ltx_video_2B` (opt-in) | [Kelsey1217/LTX-Video-2B-0.9.8-distilled-T2V-I2V-NPU-BFP16](https://huggingface.co/Kelsey1217/LTX-Video-2B-0.9.8-distilled-T2V-I2V-NPU-BFP16) | 20.0 GB / 18.6 GiB |
| `minimax_h3` (opt-in) | none: converted on your computer (see below) | about 69 GiB |

All thirteen repositories are public. The first eight are enabled by default (Qwen since Beta 4, FLUX.3 and
MOSS-Image-SFT since Beta 7, Ideogram since v0.2.2). SeedVR2, Kandinsky ImageSR, Ming-Image, Wan2.2 and LTX-Video are opt-in.
FLUX.2 text-to-image and image editing share the `flux2_klein_4B` weights, FLUX.3 text-to-image and image
editing the `flux3_image_klein` weights, Ideogram's two modes the `ideogram_4_6_dev` weights, and Ming-Image's
two modes the `ming_image_0_2` weights.

MiniMax H3 (opt-in, `--only minimax_h3`) has no packed repository: the MiniMax H3 Community License does not
let VigenFlow redistribute its weights. After you type `I agree`, `prepare_base.exe` downloads the official
checkpoints (Comfy-Org/MiniMax-H3 at the catalog's revision, `LICENSE` and the tokenizer from
MiniMaxAI/MiniMax-H3) and the LightX2V 4-step LoRA (lightx2v/Minimax-h3-Turbo), and converts them on your
computer (`src/h3_convert.cpp`). The license grants rights only outside the EU, the UK, the Republic of Korea
and the USA; there, apply to MiniMax for a license first: https://platform.minimax.io/h3-license. The text
encoder, DiT and LoRA (about 92 GB) are read from Hugging Face by byte ranges while converting, without a copy
on disk (a complete copy already in the Hugging Face cache is used instead); the small VAE files are
downloaded and deleted after converting. It needs about 80 GB free and takes about 16 minutes at 100 MB/s.
An interrupted run resumes from the last finished step; `--pack` refuses this model.

After a download (or an "up to date" check), `prepare_base.exe` also writes the text-encoder weight files the
FLUX.2, Krea 2 and Z-Image workers would otherwise convert at every load (`src/local_convert.cpp`, the same
bytes the workers make). They are not part of the packed repos, and `--pack` leaves them out. Each successful
download also requests the repo's root `config.json` once, which is how Hugging Face counts downloads.

FLUX.3 image klein's weights are under the FLUX Kommunity License: `prepare_base.exe` prints its link and
waits for `I agree` (or `--accept_license`), and keeps `LICENSE` and `Notice` in the model folder.
Ideogram 4.6 dev is under the Ideogram Non-Commercial Model Agreement, with the same prompt (see below).
MOSS-Image-SFT is Apache 2.0, with no prompt; its LoRAs are not in the package and download on first use.

The Krea 2 Turbo weights are under the Krea 2 Community License (not Apache 2.0), so before downloading
them `prepare_base.exe` prints the license and use-policy links and waits for you to type `I agree`:

```text
[prepare_base] krea2_turbo: this model has its own license: Krea 2 Community License Agreement (https://huggingface.co/Kelsey1217/Krea-2-Turbo-NPU-BFP16/blob/main/LICENSE.pdf) and Krea Acceptable Use Policy (https://www.krea.ai/krea-2-use-policy)
[prepare_base] krea2_turbo: type I agree to accept these terms and continue: I agree
```

Any other answer, or no input (not a terminal), skips the model: nothing is downloaded and the exit code is
1. `--accept_license` accepts the terms without the prompt, for unattended runs. A folder that is already up
to date is not asked again. `LICENSE.pdf` and `Notice` are unpacked into `all_model_weights/krea2_turbo/`;
keep them with any copy.

### Qwen Image 2.1 Turbo

The Qwen package is published, and since Beta 4 its catalog entry is enabled and follows the
repository's latest upload, as the other models do; `--only qwen_image_2_1_turbo` installs only Qwen.
It prepares one
`all_model_weights/qwen_image_2_1_turbo/` folder for both tasks:

- Text-to-image: `text_encoder/`, `denoising/`, `vae_decoder/`.
- Image editing: the same stages plus `vision/` and `vae_encoder/`.

The package contains both NPU packed operands and CPU tensors. Downloads, resumed unpacking, cleanup and
update detection use the existing Krea2 path. No Python, iGPU or checkpoint conversion is required by
`prepare_base.exe`. Native host executables and NPU instruction/XCLBIN bundles are separate assets;
the server registers `qwen-image-2.1-turbo` and `qwen-image-2.1-turbo-edit`,
both using this shared folder. See the [server setup](../server_unified/README.md#qwen-image-21-turbo)
for worker installation and API examples.

The weights retain the [Qwen RESEARCH LICENSE AGREEMENT](../../model_licenses/qwen_image_2_1_turbo/LICENSE):
research/evaluation use only; commercial use requires a separate license from the upstream licensor at
`model-business@notice.qwencloud.com`. The [upstream revision's license](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)
is preserved verbatim. Before downloading the shards, the tool shows the terms and asks for `I agree`,
as it does for Krea2. `--accept_license` accepts the terms for that invocation without an interactive
prompt. `LICENSE` and the attribution/conversion `Notice` must be inside the shards and are restored
alongside the stages. Missing or empty notices cause installation/packing to fail.

To download Qwen only:

```bash
./prepare_base.exe --only qwen_image_2_1_turbo --weights_root /path/to/all_model_weights
# After reviewing the license, an unattended installation can add --accept_license.
```

Pass `/path/to/all_model_weights/qwen_image_2_1_turbo` as `-w` to the corresponding native Qwen host.
The current NPU_qwen_image host supports image editing; text-to-image needs its matching host/bundles.

The published release was downloaded and unpacked with `prepare_base.exe` without a Hugging Face login.
All four shard hashes matched the local package; all 1,398 restored payload/metadata files passed SHA256
checks, and the remaining preparation manifest retained its provenance with the download origin added.
License/notice bytes, download-cache cleanup and a second-run `up to date` check passed on Linux.

### Ideogram 4.6 dev

The Ideogram weights are converted from
[ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) at commit
`3293483fef40536b15b2edbb9696ecb870432493`. To download only this model:

```bash
./prepare_base.exe --only ideogram_4_6_dev
```

It makes `all_model_weights/ideogram_4_6_dev/`, used for both text to image and image editing. The folder includes
the FLUX.2 Klein VAE encoder and decoder, so `flux2_klein_4B` is not needed.

The model is under the
[Ideogram Non-Commercial Model Agreement](../../model_licenses/ideogram_4_6_dev/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL):
non-commercial use, and commercial use only while you and your affiliates have annual revenue below US$1 million,
never as a commercial model service (section 2). Before downloading, the tool shows these terms and asks for
`I agree`; `--accept_license` accepts them for unattended runs. The VAE is Apache 2.0. `LICENSE`,
`LICENSE-FLUX.2-VAE` and `Notice` must be inside the shards and are unpacked into the folder; a package or download
without them fails. The published repo has four shards with 1,210 files.

### SeedVR2-3B (opt-in)

The SeedVR2-3B upscaler weights are converted from
[ByteDance-Seed/SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) at commit
`37255ff8cccfb01071b87f635a5948ca8d53117c`. The catalog entry is `"enabled": false`, so a plain run does not
download them; `--only seedvr2` does:

```powershell
.\prepare_base.exe --only seedvr2 --weights_root C:\VigenFlow\all_model_weights
```

It makes `all_model_weights/seedvr2/` with `dit/`, `vae_encoder/`, `vae_decoder/` and `pos_emb_bf16.bin`, the
layout that the standalone SeedVR2 `run.exe` reads (`-w`, default `../all_model_weights/seedvr2`). The weights
are Apache 2.0, so there is no license prompt. `LICENSE` and `Notice` must be inside the shards and are
unpacked beside the stages, as for Qwen; a package or download without them fails. The Beta 5 release's
`vgf-serve` serves it as `seedvr2-3B`; the server source in this repo does not have it yet. The published repo (one 4.39 GiB shard, 857 files) downloads and unpacks in about a minute, and a
second run reports `up to date`.

### Kandinsky ImageSR 2.0 (opt-in)

The Kandinsky ImageSR 2.0 weights are converted from
[kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) at commit
`124c46dec91d01085e2f13cb791bb8ca04ff5722`. A plain run does not download them; `--only kandinsky_image_sr` does:

```bash
./prepare_base.exe --only kandinsky_image_sr
```

It makes `all_model_weights/kandinsky_image_sr/` with `transformer_bfp16/`, `vae_bfp16/` and the BF16 `vae/`,
the layout the Kandinsky ImageSR worker reads (`-w`, default `models/all_model_weights/kandinsky_image_sr`).
The transformer is MIT and the VAE comes from FLUX.1-schnell under Apache 2.0, so there is no license prompt.
`LICENSE`, `LICENSE-VAE` and `Notice` are unpacked beside the stages. The published repo is one 4.97 GiB
shard with 256 files.

### Ming-Image 0.2 Design (opt-in)

The Ming-Image 0.2 Design weights are converted from
[inclusionAI/Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) at commit
`0d203f806e99f4979d26ea3d19f60a7bd4f2292b`. A plain run does not download them; `--only ming_image_0_2` does:

```bash
./prepare_base.exe --only ming_image_0_2
```

It makes `all_model_weights/ming_image_0_2/`, which the server uses for both `ming-image-0.2` and its editing
mode. The model is MIT, so there is no license prompt. `LICENSE` and `Notice` are unpacked into the folder. The
published repo has five shards.

### Wan2.2 TI2V-5B (opt-in)

The Wan2.2 weights are converted from
[Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) at commit
`921dbaf3f1674a56f47e83fb80a34bac8a8f203e`, with a 4-step LoRA merged in. A plain run does not download them;
`--only wan2_2_5B` does:

```bash
./prepare_base.exe --only wan2_2_5B
```

It makes `all_model_weights/wan2_2_5B/`, used for both text to video and image to video. The model and the LoRA are
Apache 2.0, so there is no license prompt. `LICENSE` and `Notice`, which names the LoRA, are unpacked into the
folder. The published repo has three shards.

### LTX-Video 2B (opt-in)

Run this command for a fresh install or to upgrade a Beta 8 installation in the same weights root.

```bash
./prepare_base.exe --only ltx_video_2B
```

Beta 9 installs the text-to-video and image-to-video weights together in `all_model_weights/ltx_video_2B/`.
The VAE file now includes the encoder for the first frame. The downloader prompts for the LTXV Open
Weights License before fetching shards. For unattended installation, pass `--accept_license` after
reviewing the terms. Keep `LICENSE`, `LICENSE-T5` and `Notice` with the weights.

## Choosing models: prepare_models.jsonc

- **Leave a model out:** set `"enabled": false` in its entry; it is then skipped on every run.
- **One run only:** `--only ID[,ID...]` takes just those ids and ignores `enabled`.
- **Other packed weights:** `packed_repo`, `packed_revision` (branch, tag or commit; `"main"` follows the
  latest upload) and `packed_path` (the model's folder in the repo, `""` = the repo root) choose what is
  downloaded. `id` is the output folder under the weights root (the `--weights_path` of that model's
  `run.exe`).
- `recipe`, `source` and `revision` describe the checkpoint the packed weights were converted from. They
  identify a model folder that is already up to date. Krea recipes/sources and the Qwen Image 2.1 Turbo,
  FLUX.3 image klein or Ideogram 4.6 dev id, recipe or exact upstream source turn on their respective license prompts. Other Qwen checkpoints
  are not assumed to have this license.
- Check where the folders go before the first run: if your weights are somewhere else, change
  `"weights_root"` or pass `--weights_root`; otherwise the models are downloaded again into the new place.

## What it does

- Packed format `vgf-npu-weights-1` (`src/packed_format.hpp`): ~5 GB `safetensors` shards in which each
  file of the model folder is one `U8` tensor named by its relative path, plus an index. Unpacking
  restores the folder byte for byte, `prepare_manifest.json` included. The shards open with the standard
  `safetensors` library.
- Large files download over 8 parallel connections (`--connections N`), each writing its byte range
  straight into place. Files already in the Hugging Face cache (`~/.cache/huggingface/hub`) are used in
  place; the rest go to `--cache_dir` (default `<weights_root>/.hf_sources`).
- Shards unpack while the next one downloads, and each one is deleted right after it is unpacked
  (`"keep_sources": true` or `--keep_sources` keeps them). At most two finished shards wait on disk, so a
  model needs its own size plus up to ~10 GB free while installing.
- Writes `<id>.partial/` and swaps it in when complete; the old folder stays until then. An interrupted
  run resumes: `<id>.partial/.prepare_base_progress.json` lists the shards already unpacked, and a partly
  downloaded shard continues where it stopped.
- A folder is up to date when the same packed files (Hugging Face blob ids) were unpacked before, or when
  it was converted from the same source commit and recipe. A folder without `prepare_manifest.json` is
  only replaced with `--force`.
- Only one run per weights root at a time (`flock`, `LockFileEx` on Windows, on
  `<weights_root>/.prepare.lock`, released however the process exits).
- A token (`--hf_token`, `$HF_TOKEN` or the `huggingface-cli login` token) is only needed for private
  repos; it reaches curl through the environment, never the command line or a file.

## Packing (maintainers)

`--pack` does the reverse: it packs `<weights_root>/<id>` into `<pack_dir>/<packed_path>` (default
`<weights_root>/../packed_weights`; `--shard_gb` sets the shard size) for uploading to a packed repository:

```bash
./prepare_base.exe --pack --only flux2_klein_4B
hf upload-large-folder Kelsey1217/FLUX.2-klein-4B-NPU-BFP16 ../../packed_weights/flux2_klein_4B --repo-type=model
```

Clients see the new blob ids and update on their next run.

### Publishing future Qwen weight updates

The initial Qwen package is already published and the catalog pins its verified commit. For updates,
test preparation first, upload second, then update the catalog revision. The existing
`NPU_qwen_image/packed_weights/qwen_image_2_1_turbo/` folder already has the correct format and needs
no repacking. Upload its **contents to the repository root**, including all four shards, index,
`LICENSE`, `Notice`, checksums, task profiles and restore helper. For example, from that package folder:

```bash
hf upload Kelsey1217/Qwen-Image-2.1-Turbo-NPU-BFP16 . . --repo-type=model
```

The [Hugging Face upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload#upload-a-large-folder)
documents uploading and resuming large folders. This command publishes the weights; it is a maintainer
step, not part of downloading them. Preserve the upstream license and conversion notices and describe
the NPU+CPU format in the model card. Once the
upload is complete, installations that follow `main` get it on their next `prepare_base.exe` run, so
test a candidate upload into a new weights root before publishing it. To hold installations on a
tested upload, set the Qwen entry's `packed_revision` to the **packed repository's commit hash**
(distinct from the upstream checkpoint `revision`).
