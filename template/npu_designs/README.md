# NPU designs

The source of every NPU program that FLUX.1 Schnell, FLUX.2 klein 4B and Z-Image-Turbo use. The pages of
[FLUX.1](../docs/flux1_schnell.md), [FLUX.2](../docs/flux2_klein_4B.md) and [Z-Image](../docs/z_image_turbo.md) show where each model runs them.
[Differences from the paper](../docs/paper.md) links the designs of the paper to these folders.

| Folder or file | Contents |
|---|---|
| [designs.py](designs.py) | The list of designs, with source files, shapes and compiler settings, and the designs of each model |
| [build.py](build.py) | Builds the designs and checks the result |
| [gemm/](gemm/README.md) | Matrix multiplication: `bfp16_acc_bf16/` for the text encoders and the blocks of FLUX.1 and Z-Image, and `atb_acc_bfp16/` for the FLUX.2 blocks |
| [text_encoder/](text_encoder/), [denoiser/](denoiser/), [vae_decoder/](vae_decoder/), [vae_encoder/](vae_encoder/) | The designs that only one stage uses |
| [instructions/](instructions/) | How the host moves the matrices, one DMA transfer at a time |
| [common/](common/) | Compiler helpers for the kernels |

Each design has two parts. The **array** (a Python script, usually `array.py`) places the cores and
buffers and moves the data. The **kernel** (`.cc`) is the C++ code of one core.

## The designs

GEMM means matrix multiplication, C = A × B, with A of size M × K and B of size K × N. **BF16** is
bfloat16. **BFP16** is block floating point: eight values share one exponent and take nine bytes.

| Design | Work of one core | Notes |
|---|---|---|
| `clip_nk256`, `qwen3_nk512`, `z_image_nk512`, `t5_bias`, `block_gemm` | 128 × 64 × 128 BFP16 tiles, BF16 output | One array script and one kernel with four settings. `z_image_nk512` is `qwen3_nk512` with more shapes, also for the blocks of Z-Image. `clip_nk256` and the two `nk512` designs have no bias. `t5_bias` uses two rows of cores and the others four. |
| `atb_resident`, `atb_streamed` | 192 × 128 × 96 BFP16 tiles, BFP16 output | FLUX.2 blocks. [atb_acc_bfp16/](gemm/atb_acc_bfp16/README.md) explains them. |
| `mv_clip`, `mv_num` | BF16 matrix × vector | Two small MLPs. The weights arrive as packets on two channels. |
| `input_projection`, `projection`, `z_image_projection` | 64 × 32 × 64 BF16 tiles | One array script and one kernel. FLUX.1 uses `input_projection` for two shapes. `projection` (FLUX.2) and `z_image_projection` take more shapes, also for the modulation. Z-Image uses it for the final layer too. |
| `output_projection` | 128 × 64 × 64 BF16 tiles | The 64 output values of FLUX.1, or the 128 of FLUX.2, are padded to 512. |
| `attention` | 48 queries of one head, 128 channels | The host sets the token count and the number of heads. |
| `conv_512`, `conv_256`, `conv_128` | GroupNorm scale and shift, SiLU and a 3 × 3 convolution in one pass | The CPU computes the GroupNorm statistics. The host sets the image size. |
| `conv_512_encoder` | The same as `conv_512` | The FLUX.2 VAE encoder. One more runtime parameter sets the number of input channels: 256 or 512. |
| `downsample_128`, `downsample_256`, `downsample_512` | A 3 × 3 convolution with stride 2 | The FLUX.2 VAE encoder. One array for each number of channels, and one kernel. |
| `shortcut` | 1 × 1 projection plus the residual | 512 → 256 and 256 → 128 channels |
| `pointwise` | Any other matrix product of the VAE | Also computes the attention scores and their product with the values |

**Bias.** The host writes the bias into the cores as runtime parameters, not as part of the weights.

**4352 and 4608 rows in FLUX.1.** At 1024 × 1024 there are 4096 image tokens and 256 text tokens, 4352 together.
The matrix products pad them to 4608 rows. The attention uses only the 4352 real keys and values.

## Build

You need Linux x86-64, Python 3.11 to 3.14 and XRT in `/opt/xilinx/xrt`. The compiler is AMD's
open-source Peano. No Vitis tools or license are needed. Run all commands from the project folder.

```bash
python3 -m venv build/peano-env
source build/peano-env/bin/activate
python3 -m pip install mlir_aie==1.4.3 \
    -f https://github.com/Xilinx/mlir-aie/releases/expanded_assets/v1.4.3
python3 -m pip install "llvm-aie==21.0.0.2026080301+c9c5ecb7" \
    -f https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly
```

`llvm-aie` is a nightly build. If that version is no longer listed, pick another build of commit
`c9c5ecb7`. Other versions can generate different core code.

In each new terminal:

```bash
source build/peano-env/bin/activate
source /opt/xilinx/xrt/setup.sh
site=$(python3 -c 'import site; print(site.getsitepackages()[0])')
export AIEOPT_DIR="$site/mlir_aie" PEANO_INSTALL_DIR="$site/llvm-aie"
export PATH="$AIEOPT_DIR/bin:$PATH"
```

Then:

```bash
make designs JOBS=4                          # every design of FLUX.1 Schnell
make designs JOBS=4 MODEL=flux2_klein_4B     # every design of FLUX.2 klein 4B
make designs JOBS=4 MODEL=z_image_turbo      # every design of Z-Image-Turbo
make designs DESIGN=conv_512                 # one design
make check-designs                           # check designs.py, no compiler needed
```

The result is in `build/npu/<model>/`. Your installed programs do not change. To try it:

```bash
(cd models/flux1_schnell && ./run.exe -n ../../build/npu/flux1_schnell \
    -p "A mountain lake at sunrise" -o images/lake.png)
```

To use it from now on, without `-n`:

```bash
make install-designs
```

This moves the result into `models/all_npu_files/<model>/`, replacing the programs there. For FLUX.1,
`make verify-programs` then reports differences, because it also compares the `.xclbin` files with the
release. To go back, copy the released programs again as in step 3 of the [main README](../README.md).
For FLUX.2 and Z-Image it compares only the instruction files, so it passes.

## What the build checks

- Every instruction file must match [the release](release/) byte for byte.
- For FLUX.1, `attention` and `pointwise` were already built with Peano in the release, so their programs must match
  the installed ones too.
- The release built the other programs with AMD's Chess compiler, so their core code differs. In our
  tests both gave identical images, at five sizes from 48 × 80 to 2048 × 2048. After changing a
  kernel, compare images again.

## When you edit a kernel

- `sizeof(bfp16ebs8)` is 1 in Peano, although a block takes 9 bytes. Size stack buffers in bytes.
- The `chess_*` loop hints do nothing. Give an inner K loop its own `AIE_LOOP_UNROLL_FULL`.
- `aie::inv` is an approximation in Chess and exact in Peano. [mvm_b16.cc](text_encoder/embedding_mlps/mvm_b16.cc)
  has its own copy of the approximation.
- The arrays reserve a 1 KB stack. The `input_projection` kernel needs `-O1` to fit.
- The array scripts link the kernel by its object name, such as `mm_own.o`. Change both together.
