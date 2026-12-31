# FLUX.2 klein 4B, module by module

This page follows one image through the model. For each module it links to the C++ code that calls it and, if it
runs on the NPU, to its design: the **array** places the cores and moves the data, and the **kernel** is the code
of one core.

- [Text encoder](#text-encoder): once for each prompt
- [VAE encoder](#vae-encoder): once for each reference image, only when you edit images
- [Modulation](#modulation): once, when the denoiser loads
- [Denoiser](#denoiser): four steps
- [VAE decoder](#vae-decoder): once for each image

The loop that calls the stages is in [main.cpp](../models/flux2_klein_4B/src/main.cpp).
[npu_programs.cpp](../models/flux2_klein_4B/src/npu_programs.cpp) opens the NPU programs.

Sizes are for a 1024 × 1024 image: 4096 image tokens and 512 text tokens. A matrix product C = A × B has the shape
M × K × N: A is M × K, B is K × N and C is M × N. M counts tokens, and B holds the weights. The NPU works on whole
blocks, so the shapes **on the NPU** include padding. The real sizes are in the "Used" column. In the diagrams, blue
modules run on the NPU and orange ones on the CPU. The diagrams have the same links as the tables. To use them, open
the `.svg` file from your copy of the project in a browser.

## Main differences from FLUX.1 Schnell

| | [FLUX.1 Schnell](flux1_schnell.md) | FLUX.2 klein 4B |
|---|---|---|
| Text encoder | CLIP-L and T5-XXL | The first 27 layers of Qwen3-4B |
| Text tokens | 256 | 512 |
| Blocks | 19 double-stream, 38 single-stream | 5 double-stream, 20 single-stream |
| MLP | GELU | SwiGLU: half of the 18432 values gate the other half |
| Modulation | Each block has its own | All blocks of a kind share one |
| Matrix products of the blocks | `block_gemm` | `atb_resident` and `atb_streamed`, with [asymmetric tile buffering](../npu_designs/gemm/atb_acc_bfp16/README.md) |
| Latent | 16 channels | 32 channels |
| Image editing | No | One to four reference images |

The attention and the VAE decoder use the same NPU designs in both models.

## Text encoder

[text_encoder.cpp](../models/flux2_klein_4B/src/text_encoder.cpp) runs the 27 layers of
[qwen3_encoder.hpp](../models/common/include/text_encoder/qwen3_encoder.hpp), which Z-Image-Turbo uses too. The outputs of
layers 9, 18 and 27 side by side are the text features, 512 × 7680.

![One Qwen3 layer. The seven linear layers run on the NPU, and the normalization, rotary embedding and attention on the CPU.](flux2_klein_4B/text_encoder.svg)

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Tokenizer | CPU | `tokenize` in [qwen3_tokenizer.hpp](../models/common/include/text_encoder/qwen3_tokenizer.hpp) | | |
| Q, K, V, output, MLP up, gate and down | NPU, `qwen3_nk512` | [qwen3_encoder.hpp](../models/common/include/text_encoder/qwen3_encoder.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| SiLU of the gate | NPU, inside `qwen3_nk512` | | | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| RMSNorm | CPU | `qwen3_rmsnorm_avx512` in [qwen3_ops.hpp](../models/common/include/text_encoder/qwen3_ops.hpp) | | |
| Rotary embedding | CPU | `apply_rope_avx512` in [qwen3_ops.hpp](../models/common/include/text_encoder/qwen3_ops.hpp) | | |
| Attention, 32 query heads, 8 key and value heads | CPU | `scaled_dot_product_attention_omp` in [qwen3_ops.hpp](../models/common/include/text_encoder/qwen3_ops.hpp) | | |
| Up × gate, residuals | CPU | [bf16.hpp](../models/common/include/ops/bf16.hpp) | | |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per prompt |
|---|---|---|---|---|
| Q | `qwen3_nk512` | 512 × 2560 × 4096 | 512 × 2560 × 4096 | 27 |
| K, V | `qwen3_nk512` | 512 × 2560 × 1024 | 512 × 2560 × 1024 | 2 × 27 |
| Output | `qwen3_nk512` | 512 × 4096 × 2560 | 512 × 4096 × 3072 | 27 |
| MLP up, MLP gate with SiLU | `qwen3_nk512` | 512 × 2560 × 9728 | 512 × 2560 × 10240 | 2 × 27 |
| MLP down | `qwen3_nk512` | 512 × 9728 × 2560 | 512 × 9728 × 3072 | 27 |

## VAE encoder

Only an edit runs this stage. [vae_encoder.cpp](../models/flux2_klein_4B/src/vae_encoder.cpp) encodes one to four
reference images, one after the other, each at its own size. The result is 128-channel tokens, the same kind that the
denoiser works on.

In the denoiser, the reference tokens come after the tokens of the output image. All of them go through the blocks
together, so M grows with every reference. The reference tokens are the same in every step, and the final layer
computes only the velocity of the output tokens. The rotary embedding tells the images apart: the output is image 0,
and the references are images 10, 20, 30 and 40.

The encoder has the residual blocks of the VAE decoder in the opposite order, on the same convolution arrays. It needs
four more programs: `conv_512_encoder` is `conv_512` with one more runtime parameter, so it also takes 256 input
channels, and the three `downsample` designs halve the image size. `encode()` in [vae_encoder.hpp](../models/flux2_klein_4B/include/vae_encoder/vae_encoder.hpp) lists the layers in order.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Center crop to multiples of 16 | CPU | [reference_images.cpp](../models/common/src/reference_images.cpp) | | |
| First convolution, 3 → 128 channels | CPU | `conv_in` in [vae_encoder.hpp](../models/flux2_klein_4B/include/vae_encoder/vae_encoder.hpp) | | |
| Residual blocks of down block 0 | NPU, `conv_128` | `resnet` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/conv_128/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_128/mm_own.cc) |
| Residual blocks of down block 1 | NPU, `conv_256` | `resnet` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/conv_256/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_256/mm_own.cc) |
| Residual blocks of down blocks 2 and 3 and the mid block | NPU, `conv_512_encoder` | `resnet` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/conv_512/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_512/mm_own.cc) |
| Downsampling after down blocks 0, 1 and 2 | NPU, `downsample_128`, `_256`, `_512` | `downsample_layer` in [vae_encoder.hpp](../models/flux2_klein_4B/include/vae_encoder/vae_encoder.hpp) | [128](../npu_designs/vae_encoder/downsample_128/array.py), [256](../npu_designs/vae_encoder/downsample_256/array.py), [512](../npu_designs/vae_encoder/downsample_512/array.py) | [downsample.cc](../npu_designs/vae_encoder/downsample.cc) |
| Mid-block attention | NPU, `pointwise`. Softmax on the CPU | `attention` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |
| Output convolution, 512 → 64 channels | NPU, `conv_256` | `conv` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/conv_256/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_256/mm_own.cc) |
| 1 × 1 convolution, 64 → 64 channels | NPU, `pointwise` | `conv` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |
| Latent to tokens, scale and shift by the batch-norm statistics | CPU | `tokens` in [vae_encoder.hpp](../models/flux2_klein_4B/include/vae_encoder/vae_encoder.hpp) | | |

### Shapes

For a 1024 × 1024 reference. The convolutions are height × width, then input → output channels. Each has a 3 × 3 kernel,
except the shortcuts.

| Operation | Design | Shape | Layers |
|---|---|---|---|
| First convolution | CPU | 1024 × 1024, 3 → 128 | 1 |
| Down block 0 | `conv_128` | 1024 × 1024, 128 → 128 | 4 |
| Downsampling | `downsample_128` | 1024 × 1024 → 512 × 512, 128 → 128 | 1 |
| Down block 1 | `conv_256` | 512 × 512, 128 → 256, then 256 → 256 | 1 + 3 |
| Its shortcut, 1 × 1 | `conv_256` | 512 × 512, 128 → 256 | 1 |
| Downsampling | `downsample_256` | 512 × 512 → 256 × 256, 256 → 256 | 1 |
| Down block 2 | `conv_512_encoder` | 256 × 256, 256 → 512, then 512 → 512 | 1 + 3 |
| Its shortcut, 1 × 1 | `pointwise` | 65536 × 256 × 512 in 8 runs of 8192 × 512 × 1024 | 1 |
| Downsampling | `downsample_512` | 256 × 256 → 128 × 128, 512 → 512 | 1 |
| Down block 3 and mid block | `conv_512_encoder` | 128 × 128, 512 → 512 | 4 + 4 |
| Q, K, V and output of the attention | `pointwise` | 16384 × 512 × 512 in 2 runs of 8192 × 512 × 1024 | 4 |
| Output convolution | `conv_256` | 128 × 128, 512 → 64 | 1 |
| 1 × 1 convolution | `pointwise` | 16384 × 64 × 64 in 2 runs of 8192 × 512 × 1024 | 1 |
| Latent to tokens | CPU | 128 × 128 × 32 → 4096 × 128 | |

## Modulation

[modulation.cpp](../models/flux2_klein_4B/src/modulation.cpp) turns the four timesteps into shift, scale and gate
values. The timesteps are fixed, so this does not depend on the prompt or the image.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Timestep embedding, SiLU | CPU | [time_embedding.hpp](../models/common/include/denoiser/time_embedding.hpp) | | |
| MLP of the timesteps, modulation layers | NPU, `projection` | [modulation.cpp](../models/flux2_klein_4B/src/modulation.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs |
|---|---|---|---|---|
| Timestep MLP, first layer | `projection` | 4 × 256 × 3072 | 256 × 256 × 3072 | 1 |
| Timestep MLP, second layer | `projection` | 4 × 3072 × 3072 | 256 × 3072 × 3072 | 1 |
| Double-stream blocks, image and text | `projection` | 4 × 3072 × 18432 | 256 × 3072 × 18432 | 2 |
| Single-stream blocks | `projection` | 4 × 3072 × 9216 | 256 × 3072 × 9216 | 1 |
| Final layer | `projection` | 4 × 3072 × 6144 | 256 × 3072 × 6144 | 1 |

## Denoiser

[denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) runs the four steps.
[denoiser_setup.cpp](../models/flux2_klein_4B/src/denoiser_setup.cpp) loads its weights and creates its buffers.

![One step: project the image tokens, run 5 double-stream blocks with joint attention, run 20 single-stream blocks, predict the velocity and update the latent.](flux2_klein_4B/denoiser.svg)

### Text and image tokens

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Text features, 7680 → 3072 channels, once per image | NPU, `projection` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Image tokens, 128 → 3072 channels, every step | NPU, `projection` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Starting noise | CPU | [latent.hpp](../models/flux2_klein_4B/include/denoiser/latent.hpp) | | |
| Rotary position tables | CPU | [rope.hpp](../models/common/include/denoiser/rope.hpp) | | |

### Double-stream block × 5

Image and text tokens have their own layers and meet only in the attention. `double_attention` and `double_mlp` in
[denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) show the order of the launches, and what the CPU does during each.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| LayerNorm, scale and shift | CPU | `layernorm_scale_shift_and_pack` in [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |
| Q, K, V, output, MLP up | NPU, `atb_resident` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/gemm/atb_acc_bfp16/array.py) | [mm_bfp.cc](../npu_designs/gemm/atb_acc_bfp16/mm_bfp.cc) |
| RMSNorm and rotary embedding of Q and K | CPU | `qk_rmsnorm_rope_row` in [attention_pack.hpp](../models/flux2_klein_4B/include/denoiser/attention_pack.hpp) | | |
| Joint attention, 24 heads of 128 channels | NPU, `attention` | [attention24.hpp](../runtime/ops/attention24.hpp) | [array.py](../npu_designs/denoiser/attention/array.py) | [atten_bfp.cc](../npu_designs/denoiser/attention/atten_bfp.cc) |
| Gate and residual, with the LayerNorm of the MLP | CPU | `add_gate_ln_from_c` in [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |
| SwiGLU | CPU | `swiglu_to_mlp_out_range` in [swiglu.hpp](../models/flux2_klein_4B/include/denoiser/swiglu.hpp) | | |
| MLP down | NPU, `atb_streamed` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/gemm/atb_acc_bfp16/array.py) | [mm_bfp.cc](../npu_designs/gemm/atb_acc_bfp16/mm_bfp.cc) |
| Gate and residual | CPU | `add_gate_rows_from_c` in [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |

### Single-stream block × 20

Text and image tokens are one sequence. The attention and the MLP read the same input, and one layer joins their
results. `single_blocks` in [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) runs them.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| LayerNorm, scale and shift | CPU | `layernorm_scale_shift_and_pack` in [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |
| Q, K, V, MLP up | NPU, `atb_resident` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/gemm/atb_acc_bfp16/array.py) | [mm_bfp.cc](../npu_designs/gemm/atb_acc_bfp16/mm_bfp.cc) |
| RMSNorm and rotary embedding of Q and K | CPU | `qk_rmsnorm_rope_row` in [attention_pack.hpp](../models/flux2_klein_4B/include/denoiser/attention_pack.hpp) | | |
| Attention, 24 heads of 128 channels | NPU, `attention` | [attention24.hpp](../runtime/ops/attention24.hpp) | [array.py](../npu_designs/denoiser/attention/array.py) | [atten_bfp.cc](../npu_designs/denoiser/attention/atten_bfp.cc) |
| SwiGLU | CPU | `swiglu_to_mlp_out_range` in [swiglu.hpp](../models/flux2_klein_4B/include/denoiser/swiglu.hpp) | | |
| Joined output | NPU, `atb_streamed` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/gemm/atb_acc_bfp16/array.py) | [mm_bfp.cc](../npu_designs/gemm/atb_acc_bfp16/mm_bfp.cc) |
| Gate and residual | CPU | `add_gate_rows_from_c` in [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |

### End of the step

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Final LayerNorm, scale and shift | CPU | [norm.hpp](../models/flux2_klein_4B/include/denoiser/norm.hpp) | | |
| Velocity, 3072 → 128 channels | NPU, `output_projection` | [denoiser.cpp](../models/flux2_klein_4B/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/output_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/output_projection/mm_own.cc) |
| Euler update of the latent | CPU | `bf16_axpy_into` in [bf16.hpp](../models/common/include/ops/bf16.hpp) | | |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per step |
|---|---|---|---|---|
| Text tokens to 3072 channels | `projection` | 512 × 7680 × 3072 | 512 × 7680 × 3072 | 1 per image |
| Image tokens to 3072 channels | `projection` | 4096 × 128 × 3072 | 4096 × 128 × 3072 | 1 |
| **Double-stream block, image** | | | | |
| Q, K, V, output | `atb_resident` | 4096 × 3072 × 3072 | 4608 × 3072 × 3072 | 4 × 5 |
| MLP up | `atb_resident` | 4096 × 3072 × 18432 | 4608 × 3072 × 18432, rows 0–3071 and 3072–4607 | 5 |
| MLP down | `atb_streamed` | 4096 × 9216 × 3072 | 4608 × 9216 × 3072, rows 0–3071 and 3072–4607 | 5 |
| **Double-stream block, text** | | | | |
| Q, K, V, output | `atb_resident` | 512 × 3072 × 3072 | 1536 × 3072 × 3072 | 4 × 5 |
| MLP up | `atb_resident` | 512 × 3072 × 18432 | 1536 × 3072 × 18432 | 5 |
| MLP down | `atb_streamed` | 512 × 9216 × 3072 | 768 × 9216 × 3072 | 5 |
| **Single-stream block** | | | | |
| Q, K, V | `atb_resident` | 4608 × 3072 × 3072 | 4608 × 3072 × 3072 | 3 × 20 |
| MLP up | `atb_resident` | 4608 × 3072 × 18432 | 4608 × 3072 × 18432 | 20 |
| Joined output | `atb_streamed` | 4608 × 12288 × 3072 | 4608 × 12288 × 3072, rows 0–3071 and 3072–4607 | 20 |
| **All blocks** | | | | |
| Attention, 24 heads × 128 | `attention` | Q, K and V: 4608 tokens | Q, K and V: 4608 rows | 5 + 20 |
| **Final layer** | | | | |
| Velocity | `output_projection` | 4096 × 3072 × 128 | 4096 × 3072 × 512 | 1 |

K = 12288 in the joined output is the attention result (3072) next to the MLP result (9216).

Some layers run as two launches, one for each range of rows. While the NPU computes the second range, the CPU already
works on the results of the first.

For an H × W image there are H/16 × W/16 image tokens. An edit adds the tokens of its references. The ATB designs compute 768 rows at a time, so the host rounds M
up to a multiple of 768. `atb_resident` needs at least two such blocks, so the 512 text tokens are padded to 1536 rows.
[atb_instructions.hpp](../models/flux2_klein_4B/include/denoiser/atb_instructions.hpp) writes the instructions for each
size, and [atb_layout.hpp](../models/flux2_klein_4B/include/denoiser/atb_layout.hpp) describes how A, B and C are stored.

## VAE decoder

All models share [vae_decoder.cpp](../models/common/src/vae_decoder.cpp) and
[vae_decoder.hpp](../models/common/include/vae_decoder/vae_decoder.hpp). The
[FLUX.1 page](flux1_schnell.md#vae-decoder) shows its layers. Only the start differs for FLUX.2:

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Scale and shift by the batch-norm statistics, tokens to latent | CPU | `flux2_latent` in [vae_decoder.hpp](../models/common/include/vae_decoder/vae_decoder.hpp) | | |
| 1 × 1 convolution, 32 → 32 channels | NPU, `pointwise` | `conv` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |
| First convolution, 32 → 512 channels | NPU, `pointwise` | `conv` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |

### Shapes

| Operation | Design | Used | On the NPU | Layers |
|---|---|---|---|---|
| Tokens to latent | CPU | 4096 × 128 → 128 × 128 × 32 | | |
| 1 × 1 convolution | `pointwise` | 16384 × 32 × 32 | 2 runs of 8192 × 512 × 1024 | 1 |
| First convolution | `pointwise` | 16384 × 288 × 512 | 2 runs of 8192 × 512 × 1024 | 1 |

In the first convolution, a row of A holds the 3 × 3 × 32 = 288 input values of one pixel.

## Where to go next

- [npu_designs/README.md](../npu_designs/README.md): every NPU design, and how to build them
- [gemm/README.md](../npu_designs/gemm/README.md): the two matrix multiplication designs side by side
- [Main README](../README.md): how to run the model
