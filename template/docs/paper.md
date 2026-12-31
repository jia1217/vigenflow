# Differences from the paper

The designs are described in [VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs](https://arxiv.org/abs/2612.45582).
This page says where each one is, and what this code does differently from version 1 of the paper.

## Where to find each design

| In the paper | Here |
|---|---|
| General GEMM | [gemm/bfp16_acc_bf16/](../npu_designs/gemm/bfp16_acc_bf16/README.md) |
| ATB-PR, partial weight residency (3.1.1) | `atb_resident` in [gemm/atb_acc_bfp16/](../npu_designs/gemm/atb_acc_bfp16/README.md) |
| ATB-WS, weight streaming (3.1.1) | `atb_streamed` in [gemm/atb_acc_bfp16/](../npu_designs/gemm/atb_acc_bfp16/README.md) |
| ChunkAttn (3.1.2) | [denoiser/attention/](../npu_designs/denoiser/attention/array.py) |
| FlowCNN (3.2) | [vae_decoder/](../npu_designs/vae_decoder/) `conv_*` and [vae_encoder/](../npu_designs/vae_encoder/) |
| Instructions written by the host (3.3): GEMMs | [atb_instructions.hpp](../models/flux2_klein_4B/include/denoiser/atb_instructions.hpp), [runtime_rows.hpp](../runtime/instructions/runtime_rows.hpp) |
| Instructions written by the host (3.3): ChunkAttn | [runtime_attention.hpp](../runtime/instructions/runtime_attention.hpp) |
| Instructions written by the host (3.3): FlowCNN | [conv_instructions.hpp](../models/common/include/vae_decoder/conv_instructions.hpp) |

## What is different

| | Paper | Here |
|---|---|---|
| Text stream of the FLUX.2 double-stream blocks | ATB-WS with 768 rows | Q, K, V, output and MLP up use ATB-PR with 1536 rows, the fewest it takes. Only MLP down uses ATB-WS with 768 rows. |
| VAE attention | In the decoders of all three models | Not in Z-Image. Its converted weights do not include that layer. |
| Prompt length | The text encoder runs different lengths, and FLUX.2 was also measured with 256 tokens | Prompts are padded to a fixed length: 512 tokens in FLUX.2 and Z-Image, 256 in FLUX.1 |
| K of ATB-PR | 3072, and 4096 in Table 2 | 3072 only |
| ATB-WS as the baseline of 4.3.1 | Holds 512 values of K of A in a memory tile buffer | Holds 256, as ATB-PR does |
| Halves of A in FlowCNN | Each half is packed and multiplied before the next is built | Both halves are built first, then multiplied one after the other |
| Output channels of a FlowCNN panel | 96 or 128 | 128 only |

The baselines of the paper (the integrated GPU, the AMD demo and the version that rearranges the input on the CPU) and its
energy measurements are not part of this project.

## Speed

End-to-end time for a 1024 × 1024 image with four steps, without loading the model:

| | Paper | Here |
|---|---|---|
| FLUX.2 klein 4B, 512 text tokens | 7.44 s | 8.0 s |
| FLUX.1 Schnell | 18.2 s | 19.3 s |
| Z-Image-Turbo | 17.04 s | 15.9 s |
| FLUX.2 klein 4B, edit with one 1024 × 1024 reference | 17.71 s | 15.9 s |

The times here are from a Ryzen AI 9 HX 370 with Ubuntu 24.04, one prompt and two runs each on December 31, 2026. In FLUX.2, most of
the difference is the VAE decoder: 1.5 s here and 1.05 s in the paper.
