# FLUX.1 Schnell, module by module

This page follows one image through the model. For each module it links to the C++ code that calls it and, if it
runs on the NPU, to its design: the **array** places the cores and moves the data, and the **kernel** is the code
of one core.

- [Text encoder and conditioning](#text-encoder-and-conditioning): once for each prompt
- [Denoiser](#denoiser): four steps by default
- [VAE decoder](#vae-decoder): once for each image

The loop that calls the three stages is in [main.cpp](../models/flux1_schnell/src/main.cpp).
[npu_programs.cpp](../models/flux1_schnell/src/npu_programs.cpp) opens the NPU programs.

Sizes are for a 1024 × 1024 image: 4096 image tokens and 256 text tokens. A matrix product C = A × B has the shape
M × K × N: A is M × K, B is K × N and C is M × N. M counts tokens, and B holds the weights. The NPU works on whole
blocks, so the shapes **on the NPU** include padding. The real sizes are in the "Used" column. In the diagrams, blue modules run on the
NPU and orange ones on the CPU. The diagrams have the same links as the tables. To use them, open the `.svg` file
from your copy of the project in a browser.

## Text encoder and conditioning

[text_encoder.cpp](../models/flux1_schnell/src/text_encoder.cpp) runs everything that does not change with the latent.

![CLIP-L has 12 layers and T5-XXL has 24. Their linear layers run on the NPU, and their attention, normalization and activations on the CPU. The conditioning turns the results into modulation values and text tokens.](flux1_schnell/text_encoder.svg)

### CLIP-L, 12 layers

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Tokenizer | CPU | `tokenize_clip_cpu` in [t5_clip_lib.hpp](../models/flux1_schnell/include/text_encoder/t5_clip_lib.hpp) | | |
| Q, K, V, output, MLP | NPU, `clip_nk256` | [clip_nk256_gemm.hpp](../models/flux1_schnell/include/text_encoder/clip_nk256_gemm.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| Attention, LayerNorm, QuickGELU, residuals | CPU | `clip_text_forward` in [t5_clip_lib.hpp](../models/flux1_schnell/include/text_encoder/t5_clip_lib.hpp) | | |

### T5-XXL, 24 layers

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Tokenizer | CPU | `tokenize_t5_cpu` in [t5_clip_lib.hpp](../models/flux1_schnell/include/text_encoder/t5_clip_lib.hpp) | | |
| Q, K, V, output, MLP | NPU, `t5_bias` | [t5_bfp_gemm.hpp](../models/flux1_schnell/include/text_encoder/t5_bfp_gemm.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| Attention, RMSNorm, GELU, residuals | CPU | `t5_block_forward` in [t5_clip_lib.hpp](../models/flux1_schnell/include/text_encoder/t5_clip_lib.hpp) | | |

### Conditioning

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| MLP of the pooled CLIP vector | NPU, `mv_clip` | [text_encoder.cpp](../models/flux1_schnell/src/text_encoder.cpp) | [mv_clip.py](../npu_designs/text_encoder/embedding_mlps/mv_clip.py) | [mvm_b16.cc](../npu_designs/text_encoder/embedding_mlps/mvm_b16.cc) |
| Timestep embedding | CPU | [time_embedding.hpp](../models/flux1_schnell/include/text_encoder/time_embedding.hpp) | | |
| MLP of the timesteps | NPU, `mv_num` | [text_encoder.cpp](../models/flux1_schnell/src/text_encoder.cpp) | [mv_num.py](../npu_designs/text_encoder/embedding_mlps/mv_num.py) | [mvm_b16.cc](../npu_designs/text_encoder/embedding_mlps/mvm_b16.cc) |
| Modulation: shift, scale and gate of every block | NPU, `t5_bias` | [mod_bfp_gemm.hpp](../models/flux1_schnell/include/text_encoder/mod_bfp_gemm.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| Text tokens, 4096 → 3072 channels | NPU, `input_projection` | [text_encoder.cpp](../models/flux1_schnell/src/text_encoder.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |
| Rotary position tables | CPU | [rope.hpp](../models/flux1_schnell/include/text_encoder/rope.hpp) | | |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per prompt |
|---|---|---|---|---|
| CLIP Q, K, V, output | `clip_nk256` | 77 × 768 × 768 | 512 × 768 × 1024 | 4 × 12 |
| CLIP MLP up | `clip_nk256` | 77 × 768 × 3072 | 512 × 768 × 3072 | 12 |
| CLIP MLP down | `clip_nk256` | 77 × 3072 × 768 | 512 × 3072 × 1024 | 12 |
| T5 Q, K, V, output | `t5_bias` | 256 × 4096 × 4096 | 256 × 4096 × 4096 | 4 × 24 |
| T5 MLP gate and value | `t5_bias` | 256 × 4096 × 10240 | 256 × 4096 × 10240 | 2 × 24 |
| T5 MLP down | `t5_bias` | 256 × 10240 × 4096 | 256 × 10240 × 4096 | 24 |
| MLP of the pooled vector | `mv_clip` | 768 → 3072 → 3072 | 768 → 3072, then 3072 → 3072 | 1 + 1 |
| MLP of the timesteps | `mv_num` | 4 vectors, 256 → 3072 → 3072 | 256 → 3072, then 3072 → 3072 | 1 + 1 |
| Modulation, double-stream blocks | `t5_bias` | 4 × 3072 × 18432 | 256 × 3072 × 9216, in two halves | 2 × 2 × 19 |
| Modulation, single-stream blocks | `t5_bias` | 4 × 3072 × 9216 | 256 × 3072 × 9216 | 38 |
| Modulation, final layer | `t5_bias` | 4 × 3072 × 6144 | 256 × 3072 × 6144 | 1 |
| Text tokens to 3072 channels | `input_projection` | 256 × 4096 × 3072 | 256 × 4096 × 3072 | 1 |

The modulation has one row for each of the four steps. The double-stream blocks need six values per channel for each
stream (two sets of shift, scale and gate), the single-stream blocks three, and the final layer two.

## Denoiser

[denoiser.cpp](../models/flux1_schnell/src/denoiser.cpp) repeats this for every step. All the large layers of the
57 blocks use two NPU designs: `block_gemm` and `attention`.

![One step: project the image tokens, run 19 double-stream blocks with joint attention, join the tokens, run 38 single-stream blocks, predict the velocity and update the latent.](flux1_schnell/denoiser.svg)

### Start of the step

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Image tokens, 64 → 3072 channels | NPU, `input_projection` | [denoiser.cpp](../models/flux1_schnell/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/input_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/input_projection/mm_own.cc) |

### Double-stream block × 19

Image and text tokens have their own layers and meet only in the attention.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| LayerNorm, scale and shift | CPU | `layernorm_modulate_pack_bfp16` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Q, K, V, output, MLP up and down | NPU, `block_gemm` | [denoising_bfp.hpp](../models/flux1_schnell/include/denoiser/denoising_bfp.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| RMSNorm and rotary embedding of Q and K | CPU | `rmsnorm_rope_pack_attention` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Joint attention, 24 heads of 128 channels | NPU, `attention` | [attention24.hpp](../runtime/ops/attention24.hpp) | [array.py](../npu_designs/denoiser/attention/array.py) | [atten_bfp.cc](../npu_designs/denoiser/attention/atten_bfp.cc) |
| GELU | CPU | `gelu_pack_bfp16` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Gate and residual | CPU | `apply_add_gate_avx512` in [modulate.hpp](../models/flux1_schnell/include/denoiser/modulate.hpp) | | |

### Single-stream block × 38

Text and image tokens are one sequence. The attention and the MLP read the same input, and one layer joins their results.

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| LayerNorm, scale and shift | CPU | `layernorm_modulate_pack_bfp16` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Q, K, V, MLP up, joined output | NPU, `block_gemm` | [denoising_bfp.hpp](../models/flux1_schnell/include/denoiser/denoising_bfp.hpp) | [array.py](../npu_designs/gemm/bfp16_acc_bf16/array.py) | [mm_own.cc](../npu_designs/gemm/bfp16_acc_bf16/mm_own.cc) |
| RMSNorm and rotary embedding of Q and K | CPU | `rmsnorm_rope_pack_attention` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Attention, 24 heads of 128 channels | NPU, `attention` | [attention24.hpp](../runtime/ops/attention24.hpp) | [array.py](../npu_designs/denoiser/attention/array.py) | [atten_bfp.cc](../npu_designs/denoiser/attention/atten_bfp.cc) |
| GELU | CPU | `gelu_pack_bfp16` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |
| Gate and residual, with the next block's LayerNorm | CPU | `gate_residual_layernorm_modulate_pack_bfp16` in [denoising_fused.hpp](../models/flux1_schnell/include/denoiser/denoising_fused.hpp) | | |

### End of the step

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| Final LayerNorm | CPU | [layernorm.hpp](../models/flux1_schnell/include/ops/layernorm.hpp) | | |
| Final scale and shift | CPU | `scale_shift_bf16_avx512` in [modulate.hpp](../models/flux1_schnell/include/denoiser/modulate.hpp) | | |
| Velocity, 3072 → 64 channels | NPU, `output_projection` | [denoiser.cpp](../models/flux1_schnell/src/denoiser.cpp) | [array.py](../npu_designs/denoiser/output_projection/array.py) | [mm_own.cc](../npu_designs/denoiser/output_projection/mm_own.cc) |
| Euler update of the latent | CPU | `bf16_axpy_into` in [pad_qk.hpp](../models/flux1_schnell/include/ops/pad_qk.hpp) | | |

### Shapes

| Operation | Design | Used | On the NPU, M × K × N | Runs per step |
|---|---|---|---|---|
| Image tokens to 3072 channels | `input_projection` | 4096 × 64 × 3072 | 4096 × 64 × 3072 | 1 |
| **Double-stream block, image** | | | | |
| Q, K, V, output | `block_gemm` | 4096 × 3072 × 3072 | 4096 × 3072 × 3072 | 4 × 19 |
| MLP up | `block_gemm` | 4096 × 3072 × 12288 | 4096 × 3072 × 12288 | 19 |
| MLP down | `block_gemm` | 4096 × 12288 × 3072 | 4096 × 12288 × 3072 | 19 |
| **Double-stream block, text** | | | | |
| Q, K, V, output | `block_gemm` | 256 × 3072 × 3072 | 512 × 3072 × 3072 | 4 × 19 |
| MLP up | `block_gemm` | 256 × 3072 × 12288 | 512 × 3072 × 12288 | 19 |
| MLP down | `block_gemm` | 256 × 12288 × 3072 | 512 × 12288 × 3072 | 19 |
| **Single-stream block** | | | | |
| Q, K, V | `block_gemm` | 4352 × 3072 × 3072 | 4608 × 3072 × 3072 | 3 × 38 |
| MLP up | `block_gemm` | 4352 × 3072 × 12288 | 4608 × 3072 × 12288 | 38 |
| Joined output | `block_gemm` | 4352 × 15360 × 3072 | 4608 × 15360 × 3072 | 38 |
| **All blocks** | | | | |
| Attention, 24 heads × 128 | `attention` | Q, K and V: 4352 tokens | Q: 4608 rows. K and V: 4352 | 19 + 38 |
| **Final layer** | | | | |
| Velocity | `output_projection` | 4096 × 3072 × 64 | 4096 × 3072 × 512 | 1 |

K = 15360 in the joined output is the attention result (3072) next to the MLP result (12288).

For an H × W image there are H/16 × W/16 image tokens. The host rounds M up to a multiple of 512, the attention
queries to 1536 and the keys and values to 128, and writes the new size into the instructions.

## VAE decoder

[vae_decoder.cpp](../models/common/src/vae_decoder.cpp) decodes the latent and writes the image. `decode()` in
[vae_decoder.hpp](../models/common/include/vae_decoder/vae_decoder.hpp) lists the layers in order.

![The first convolution and the mid-block attention use pointwise. The mid block and up blocks 0 and 1 use conv_512, up block 2 uses conv_256, and up block 3 and the output use conv_128. Two shortcuts use their own design.](flux1_schnell/vae_decoder.svg)

| Module | Runs on | C++ | Array | Kernel |
|---|---|---|---|---|
| First convolution, 16 → 512 channels | NPU, `pointwise` | [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |
| Mid-block attention | NPU, `pointwise`. Softmax on the CPU | `attention` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | [array.py](../npu_designs/vae_decoder/pointwise/array.py) | [mm_own.cc](../npu_designs/vae_decoder/pointwise/mm_own.cc) |
| Residual blocks of the mid block, up blocks 0 and 1 with their upsamplers | NPU, `conv_512` | [conv_arrays.hpp](../models/common/include/vae_decoder/conv_arrays.hpp) | [array.py](../npu_designs/vae_decoder/conv_512/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_512/mm_own.cc) |
| Up block 2 with its upsampler | NPU, `conv_256` | [conv_arrays.hpp](../models/common/include/vae_decoder/conv_arrays.hpp) | [array.py](../npu_designs/vae_decoder/conv_256/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_256/mm_own.cc) |
| Up block 3 and the output convolution | NPU, `conv_128` | [conv_arrays.hpp](../models/common/include/vae_decoder/conv_arrays.hpp) | [array.py](../npu_designs/vae_decoder/conv_128/array.py) | [mm_own.cc](../npu_designs/vae_decoder/conv_128/mm_own.cc) |
| Shortcuts of up blocks 2 and 3 | NPU, `shortcut` | `npu_skip` in [vae_decoder.hpp](../models/common/include/vae_decoder/vae_decoder.hpp) | [array.py](../npu_designs/vae_decoder/shortcut/array.py) | [mm_own.cc](../npu_designs/vae_decoder/shortcut/mm_own.cc) |
| GroupNorm statistics | CPU | `group_statistics` in [vae_layers.hpp](../models/common/include/vae_decoder/vae_layers.hpp) | | |
| Writing the image | CPU | `write_image` in [vae_decoder.cpp](../models/common/src/vae_decoder.cpp) | | |

### Shapes

The convolutions are height × width, then input → output channels. Each has a 3 × 3 kernel.

| Operation | Design | Used | On the NPU | Layers |
|---|---|---|---|---|
| First convolution | `pointwise` | 16384 × 144 × 512 | 2 runs of 8192 × 512 × 1024 | 1 |
| Attention Q, K, V, output | `pointwise` | 16384 × 512 × 512 | 2 runs of 8192 × 512 × 1024 | 4 |
| Attention scores, Q × K | `pointwise` | 16384 × 512 × 16384 | 16384 × 512 × 16384 | 1 |
| Attention result, scores × V | `pointwise` | 16384 × 16384 × 512 | 16384 × 16384 × 1024 | 1 |
| Mid block and up block 0 | `conv_512` | 128 × 128, 512 → 512 | Same | 4 + 6 |
| Upsampling in up block 0 | `conv_512` | 256 × 256, 512 → 512 | Same | 1 |
| Up block 1 | `conv_512` | 256 × 256, 512 → 512 | Same | 6 |
| Upsampling in up block 1 | `conv_512` | 512 × 512, 512 → 512 | Same | 1 |
| Up block 2 | `conv_256` | 512 × 512, 512 → 256, then 256 → 256 | Same | 1 + 5 |
| Upsampling in up block 2 | `conv_256` | 1024 × 1024, 256 → 256 | Same | 1 |
| Up block 3 | `conv_128` | 1024 × 1024, 256 → 128, then 128 → 128 | Same | 1 + 5 |
| Output convolution | `conv_128` | 1024 × 1024, 128 → 3 | 128 → 128 | 1 |
| Shortcut of up block 2 | `shortcut` | 262144 × 512 × 256 | Same | 1 |
| Shortcut of up block 3 | `shortcut` | 1048576 × 256 × 128 | Same | 1 |

16384 is 128 × 128, the number of latent pixels. In the first convolution, a row of A holds the 3 × 3 × 16 = 144
input values of one pixel. The shortcuts have one row per pixel.

From up block 1 on, the convolution designs also apply the GroupNorm scale and shift and SiLU. Before that, the CPU
does. Very small images can use a different convolution design, or do more of this on the CPU.

## Where to go next

- [npu_designs/README.md](../npu_designs/README.md): every NPU design, and how to build them
- [gemm/README.md](../npu_designs/gemm/README.md): the matrix multiplication in detail
- [Main README](../README.md): how to run the model
