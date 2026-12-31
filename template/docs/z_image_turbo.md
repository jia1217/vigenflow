# Z-Image-Turbo, module by module

This page follows one image through the model. For each module it links to the C++ code that calls it and, if it
runs on the NPU, to its design: the **array** places the cores and moves the data, and the **kernel** is the code
of one core.

- [Text encoder](#text-encoder): once for each prompt
- [Modulation](#modulation): once, when the denoiser loads
- [Denoiser](#denoiser): eight steps, or four to seven with `--steps`. The web page starts with four
- [VAE decoder](#vae-decoder): once for each image

The loop that calls the stages is in [main.cpp](../models/z_image_turbo/src/main.cpp).
[npu_programs.cpp](../models/z_image_turbo/src/npu_programs.cpp) opens the NPU programs.

Sizes are for a 1024 × 1024 image: 4096 image tokens and 512 text tokens. A matrix product C = A × B has the shape
M × K × N: A is M × K, B is K × N and C is M × N. M counts tokens, and B holds the weights. The NPU works on whole
blocks, so the shapes **on the NPU** include padding. The real sizes are in the "Used" column. In the diagram, blue
modules run on the NPU and orange ones on the CPU. The diagram has the same links as the tables. To use them, open
the `.svg` file from your copy of the project in a browser.

## Main differences from the FLUX models

| | [FLUX.1 Schnell](flux1_schnell.md) | [FLUX.2 klein 4B](flux2_klein_4B.md) | Z-Image-Turbo |
|---|---|---|---|
| Text encoder | CLIP-L and T5-XXL | The first 27 layers of Qwen3-4B | The first 35 layers of Qwen3-4B |
| Channels | 3072 | 3072 | 3840 |
| Attention | 24 heads × 128 | 24 heads × 128 | 30 heads × 128 |
| Blocks | 19 double-stream, 38 single-stream | 5 double-stream, 20 single-stream | 2 for the caption, 2 for the image, 30 for both together |
| MLP | GELU | SwiGLU | SwiGLU |
| Modulation | Shift, scale and gate | Shift, scale and gate | Scale and gate, no shift |
| Matrix products of the blocks | `block_gemm` | `atb_resident` and `atb_streamed` | `z_image_nk512` |
| Steps | 4 | 4 | 8 |

All 34 blocks have the same layers, so one function, `run_block` in [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp), runs them all.

## Text encoder

[text_encoder.cpp](../models/z_image_turbo/src/text_encoder.cpp) wraps the prompt in the chat template and runs 35 layers of
[qwen3_encoder.hpp](../models/common/include/text_encoder/qwen3_encoder.hpp). FLUX.2 uses the same layers, and
[its page](flux2_klein_4B.md#text-encoder) shows them one by one. Here they run on the design `z_image_nk512`, which
has the same array and kernel as `qwen3_nk512`. The text features are the output of layer 35, 512 × 2560.

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per prompt |
|---|---|---|---|---|
| Q | `z_image_nk512` | 512 × 2560 × 4096 | 512 × 2560 × 4096 | 35 |
| K, V | `z_image_nk512` | 512 × 2560 × 1024 | 512 × 2560 × 1024 | 2 × 35 |
| Output | `z_image_nk512` | 512 × 4096 × 2560 | 512 × 4096 × 3072 | 35 |
| MLP up, MLP gate with SiLU | `z_image_nk512` | 512 × 2560 × 9728 | 512 × 2560 × 10240 | 2 × 35 |
| MLP down | `z_image_nk512` | 512 × 9728 × 2560 | 512 × 9728 × 3072 | 35 |

## Modulation

[modulation.cpp](../models/z_image_turbo/src/modulation.cpp) turns the noise levels into scale and gate values. One pass computes them for
every number of steps from 4 to 8, which makes 4 + 5 + 6 + 7 + 8 = 30 rows.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Noise levels | CPU | `sigma` in [modulation.cpp](../models/z_image_turbo/src/modulation.cpp) | | |
| Timestep embedding, SiLU | CPU | [time_embedding.hpp](../models/common/include/denoiser/time_embedding.hpp) | | |
| MLP of the timesteps, modulation layers | NPU, `z_image_projection` | [modulation.cpp](../models/z_image_turbo/src/modulation.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs |
|---|---|---|---|---|
| Timestep MLP, first layer | `z_image_projection` | 30 × 256 × 1024 | 256 × 256 × 1024 | 1 |
| Timestep MLP, second layer | `z_image_projection` | 30 × 1024 × 256 | 256 × 1024 × 512 | 1 |
| Image and joint blocks | `z_image_projection` | 30 × 256 × 15360 | 256 × 256 × 15360 | 2 + 30 |
| Final layer | `z_image_projection` | 30 × 256 × 3840 | 256 × 256 × 4096 | 1 |

## Denoiser

[denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) runs the steps. [denoiser_setup.cpp](../models/z_image_turbo/src/denoiser_setup.cpp) loads the weights and creates the buffers.

![The caption passes 2 blocks once. In each step the image tokens pass 2 blocks, then both pass 30 blocks together. The final layer predicts the velocity, and the CPU updates the latent.](z_image_turbo/denoiser.svg)

### Text and image tokens

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Text features, 2560 → 3840 channels, once per image | NPU, `z_image_projection` | `encode_caption` in [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Image tokens, 64 → 3840 channels, every step | NPU, `z_image_projection` | [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Starting noise | CPU | [latent.hpp](../models/z_image_turbo/include/denoiser/latent.hpp) | | |
| Rotary position tables | CPU | [rope.hpp](../models/common/include/denoiser/rope.hpp) | | |

### A block

The caption blocks have no modulation, so they do not depend on the step and run once per image. The 2 image blocks and
the 30 joint blocks run in every step.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| RMSNorm and scale | CPU | `rmsnorm_scale_pack` in [norm.hpp](../models/z_image_turbo/include/denoiser/norm.hpp) | | |
| Q, K, V, output, MLP up, gate and down | NPU, `z_image_nk512` | [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| RMSNorm and rotary embedding of Q and K | CPU | `pack_q` and `pack_k` in [attention_pack.hpp](../models/z_image_turbo/include/denoiser/attention_pack.hpp) | | |
| Attention, 30 heads of 128 channels | NPU, `attention` | [attention24.hpp](../runtime/ops/attention24.hpp) | [array.py](../npu_designs/denoiser/attention/array.py) | [atten_bfp.cc](../npu_designs/denoiser/attention/atten_bfp.cc) |
| RMSNorm, gate and residual, with the RMSNorm of the MLP | CPU | `residual_norm_pack` in [norm.hpp](../models/z_image_turbo/include/denoiser/norm.hpp) | | |
| SwiGLU | CPU | `swiglu_pack` in [swiglu.hpp](../models/z_image_turbo/include/denoiser/swiglu.hpp) | | |
| RMSNorm, gate and residual | CPU | `add_rmsnorm` in [norm.hpp](../models/z_image_turbo/include/denoiser/norm.hpp) | | |

### End of the step

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Final LayerNorm and scale | CPU | `layernorm_scale` in [norm.hpp](../models/z_image_turbo/include/denoiser/norm.hpp) | | |
| Velocity, 3840 → 64 channels | NPU, `z_image_projection` | [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Euler update of the latent | CPU | [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) | | |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per step |
|---|---|---|---|---|
| Caption to 3840 channels | `z_image_projection` | 512 × 2560 × 3840 | 512 × 2560 × 4096 | 1 per image |
| Image tokens to 3840 channels | `z_image_projection` | 4096 × 64 × 3840 | 4096 × 64 × 4096 | 1 |
| **Blocks** | | | | |
| Q, K, V, output | `z_image_nk512` | M × 3840 × 3840 | M × 4096 × 4096 | 4 per block |
| MLP up, MLP gate | `z_image_nk512` | M × 3840 × 10240 | M × 4096 × 10240 | 2 per block |
| MLP down | `z_image_nk512` | M × 10240 × 3840 | M × 10240 × 4096 | 1 per block |
| Attention, 30 heads × 128 | `attention` | Q, K and V: M tokens | Q, K and V: M tokens | 1 per block |
| **Final layer** | | | | |
| Velocity | `z_image_projection` | 4096 × 3840 × 64 | 4096 × 3840 × 512 | 1 |

| Blocks | M | Number |
|---|---|---|
| Caption | 512 | 2 per image |
| Image | 4096 | 2 per step |
| Image and caption | 4608 | 30 per step |

For an H × W image there are H/16 × W/16 image tokens. The host rounds the rows of the matrix products up to a multiple
of 512 and writes that number into the instructions.

## VAE decoder

All models share [vae_decoder.cpp](../models/common/src/vae_decoder.cpp) and
[vae_decoder.hpp](../models/common/include/vae_decoder/vae_decoder.hpp). The [FLUX.1 page](flux1_schnell.md#vae-decoder) shows its layers and
shapes. The latent has 16 channels, as in FLUX.1. The converted Z-Image weights do not include the mid-block attention, so
the decoder skips that layer.

## Where to go next

- [npu_designs/README.md](../npu_designs/README.md): every NPU design, and how to build them
- [gemm/README.md](../npu_designs/gemm/README.md): the two matrix multiplication designs side by side
- [Main README](../README.md): how to run the model
