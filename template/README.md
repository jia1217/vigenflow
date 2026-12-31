# FLUX.1 Schnell, FLUX.2 klein and Z-Image-Turbo on the NPU

The full source of three VigenFlow models for AMD Ryzen AI PCs: the C++ programs that run them, and
the NPU programs they use. They turn a prompt into an image on the NPU, and you can rebuild every
part with open-source tools.

```text
prompt → text encoder → denoiser → VAE decoder → image
                          ↑
reference images → VAE encoder          only for an edit, FLUX.2
```

| Model | `MODEL=` | Text encoder | Denoiser | Steps | Module by module |
|---|---|---|---|---|---|
| FLUX.1 Schnell | `flux1_schnell` | CLIP-L and T5-XXL | 19 double-stream and 38 single-stream blocks | 4 | [flux1_schnell.md](docs/flux1_schnell.md) |
| FLUX.2 klein 4B | `flux2_klein_4B` | Qwen3-4B | 5 double-stream and 20 single-stream blocks | 4 | [flux2_klein_4B.md](docs/flux2_klein_4B.md) |
| Z-Image-Turbo | `z_image_turbo` | Qwen3-4B | 2 caption, 2 image and 30 joint blocks | 8 | [z_image_turbo.md](docs/z_image_turbo.md) |

FLUX.2 klein can also edit images: give it one to four reference images and say what to change.

## How a model runs

Start with `main.cpp` of [FLUX.1](models/flux1_schnell/src/main.cpp),
[FLUX.2](models/flux2_klein_4B/src/main.cpp) or [Z-Image](models/z_image_turbo/src/main.cpp). It is one short loop that calls the stages:

| Stage | FLUX.1 Schnell | FLUX.2 klein 4B | Z-Image-Turbo | NPU designs |
|---|---|---|---|---|
| Text encoder | [text_encoder.cpp](models/flux1_schnell/src/text_encoder.cpp), [headers](models/flux1_schnell/include/text_encoder/) | [text_encoder.cpp](models/flux2_klein_4B/src/text_encoder.cpp), [layers](models/common/include/text_encoder/qwen3_encoder.hpp) | [text_encoder.cpp](models/z_image_turbo/src/text_encoder.cpp), the same layers | [text_encoder/](npu_designs/text_encoder/), [gemm/](npu_designs/gemm/README.md) |
| VAE encoder, for an edit | | [vae_encoder.cpp](models/flux2_klein_4B/src/vae_encoder.cpp), [headers](models/flux2_klein_4B/include/vae_encoder/) | | [vae_encoder/](npu_designs/vae_encoder/), [vae_decoder/](npu_designs/vae_decoder/) |
| Denoiser | [denoiser.cpp](models/flux1_schnell/src/denoiser.cpp), [headers](models/flux1_schnell/include/denoiser/) | [denoiser.cpp](models/flux2_klein_4B/src/denoiser.cpp), [headers](models/flux2_klein_4B/include/denoiser/) | [denoiser.cpp](models/z_image_turbo/src/denoiser.cpp), [headers](models/z_image_turbo/include/denoiser/) | [denoiser/](npu_designs/denoiser/), [gemm/](npu_designs/gemm/README.md) |
| VAE decoder | [vae_decoder.cpp](models/common/src/vae_decoder.cpp), [headers](models/common/include/vae_decoder/) | The same code | The same code | [vae_decoder/](npu_designs/vae_decoder/) |

![FLUX.1 Schnell: CLIP-L and T5-XXL encode the prompt. Each denoising step runs 19 double-stream and 38 single-stream blocks. The VAE decoder turns the final latent into an image.](docs/flux1_schnell/overview.svg)

This is FLUX.1 Schnell. The pages of [FLUX.2](docs/flux2_klein_4B.md) and [Z-Image](docs/z_image_turbo.md) list what
is different there.

### From C++ to the NPU core

An **array** is a Python script that places the NPU cores and moves the data. A **kernel**
is the C++ code of one core. Together they compile into one `.xclbin` program. The pages of
[FLUX.1](docs/flux1_schnell.md), [FLUX.2](docs/flux2_klein_4B.md) and [Z-Image](docs/z_image_turbo.md) link
every module to its C++ code, array and kernel. [designs.py](npu_designs/designs.py) lists the program files.
[Differences from the paper](docs/paper.md) finds each design of the VigenFlow paper here and lists what differs.

The CPU runs the rest: tokenizers, text attention, normalization, activations, rotary embeddings,
residuals and the Euler update. It prepares the next input while the NPU works on the current one.

An instruction file tells a program how to run one shape. For other image sizes, the C++ code writes
new instructions for the same program.

## Folders

```text
├── models/
│   ├── flux1_schnell/  flux2_klein_4B/  z_image_turbo/     one folder per model
│   │   ├── src/
│   │   │   ├── main.cpp            the pipeline
│   │   │   ├── text_encoder.cpp denoiser.cpp     stages of this model
│   │   │   ├── vae_encoder.cpp     FLUX.2: the reference images of an edit
│   │   │   ├── npu_programs.cpp    opens the NPU programs
│   │   │   └── weights.cpp         loads the small weight tables
│   │   └── include/                headers, by stage
│   └── common/                 the code that the models share
│       ├── src/vae_decoder.cpp     the last stage
│       ├── include/text_encoder/   the Qwen3 layers of FLUX.2 and Z-Image
│       └── include/worker/         command line, LoRA, memory check, preview, server requests
├── npu_designs/            the NPU programs, by stage. designs.py lists them all
├── runtime/                buffers, program launches and instruction patching on top of XRT
├── tools/                  weight downloader, web server, tests
└── docs/                   the module-by-module guide of each model
```

To follow a model you can skip `preview.cpp`, `tools/`, and everything in `models/common/` except the
VAE decoder and the text encoder. The server and the weight downloader are the ones VigenFlow uses for all its models,
so they also mention other models.

## Quick start

| You need | |
|---|---|
| Processor | AMD Ryzen AI with an XDNA 2 NPU and AVX-512 BF16. Tested on the Ryzen AI 9 HX 370. |
| System | Ubuntu 24.04 x86-64 |
| NPU driver | The [AMD XDNA driver](https://github.com/amd/xdna-driver) and XRT in `/opt/xilinx/xrt`, with the development headers |
| Free memory, FLUX.1 | About 11 GiB up to 1024 × 1024 and 13 GiB at 2048 × 2048. The server needs about 22 GiB to keep the model loaded between images. |
| Free memory, FLUX.2 | About 6 GiB up to 1024 × 1024 and 10 GiB at 2048 × 2048. The server needs about 13 GiB to keep the model loaded between images. |
| Free memory, Z-Image | About 9 GiB up to 1024 × 1024 and 10 GiB at 2048 × 2048. The server needs about 16 GiB to keep the model loaded between images. |
| Disk space | 29 GB for the FLUX.1 weights, 13 GB for FLUX.2, 16 GB for Z-Image |

**1. Get the code and the build tools.** This downloads only this folder and the FLUX.1 NPU programs, not the
whole repository:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/jia1217/vigenflow.git
cd vigenflow
git sparse-checkout set template src/npu_files/flux1_schnell
cd template
```

The tokenizer also needs Rust, from [rustup.rs](https://rustup.rs).

```bash
sudo apt install build-essential g++-13 cmake git curl python3 python3-venv \
    libboost-program-options-dev libboost-filesystem-dev nlohmann-json3-dev \
    libstb-dev libpng-dev zlib1g-dev uuid-dev libdrm-dev
```

**2. Build the program and download the weights.** Run this and all later commands from this folder.
The commands use FLUX.1 Schnell. For another model, add `MODEL=flux2_klein_4B` or
`MODEL=z_image_turbo` to each `make` command that builds, downloads or checks a model, for example
`make worker MODEL=z_image_turbo`.

```bash
make deps
make worker
make weights
```

**3. Get the NPU programs.** For FLUX.1, copy the released ones from this repository:

```bash
mkdir -p models/all_npu_files
cp -r ../src/npu_files/flux1_schnell models/all_npu_files/
make verify-programs
```

Or build them yourself in a few minutes, after
[installing the compiler](npu_designs/README.md#build). For FLUX.2 and Z-Image this is the only way, because
their released programs are arranged differently and do not work with this code:

```bash
make designs MODEL=flux2_klein_4B
make install-designs MODEL=flux2_klein_4B    # the same for z_image_turbo
```

**4. Make an image.**

```bash
(cd models/flux1_schnell && ./run.exe -p "A mountain lake at sunrise" -o images/lake.png)
(cd models/flux2_klein_4B && ./run.exe -p "A mountain lake at sunrise" -o images/lake.png)
(cd models/z_image_turbo && ./run.exe -p "A mountain lake at sunrise" -o images/lake.png)
```

FLUX.2 klein edits an image when you pass one with `-i`. Up to four work, separated by spaces, for example
to put an object from the second image into the first:

```bash
(cd models/flux2_klein_4B && ./run.exe -i images/lake.png -p "Make it a snowy winter day" -o images/winter.png)
```

The output is 1024 × 1024 unless you set `--width` and `--height`.

`./run.exe --help` lists the options, including size, steps, seed and LoRA.

**5. Use it in the browser.** Open [127.0.0.1:11283](http://127.0.0.1:11283/) after this:

```bash
make server
./tools/server/vigenflow_ubuntu/vgf-serve --model flux1-schnell
```

For FLUX.2, use `--model flux2-klein-4B`. The page also has its editing model. For Z-Image, use
`--model z-image-turbo`.

`make` lists every command. To change something, see [CONTRIBUTING.md](CONTRIBUTING.md).
To run another diffusion transformer on the NPU, see [Add your own model](docs/add_a_model.md).

## License

The VigenFlow source code uses the [Apache License 2.0](LICENSE). Some files come from other
projects and keep their own licenses, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
FLUX.1 Schnell, FLUX.2 klein 4B and Z-Image-Turbo are also under Apache 2.0. Each LoRA has its own terms.
