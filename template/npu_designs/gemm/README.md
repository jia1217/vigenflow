# Matrix multiplication (GEMM)

Two designs for C = A × B with BFP16 inputs, on eight columns of cores:

| Folder | Used by | Choose it for |
|---|---|---|
| [bfp16_acc_bf16/](bfp16_acc_bf16/README.md) | FLUX.1, Z-Image-Turbo, and the FLUX.2 text encoder | Layers with a bias or an activation, and better accuracy |
| [atb_acc_bfp16/](atb_acc_bfp16/README.md) | The FLUX.2 denoiser | Large layers without a bias, where speed matters most |

The end of each name is the format in which the partial sums accumulate. ATB means asymmetric tile buffering,
a method of [Wang et al.](https://arxiv.org/abs/2511.16041).

| | `bfp16_acc_bf16` | `atb_acc_bfp16` |
|---|---|---|
| Tile M × K × N | 128 × 64 × 128 | 192 × 128 × 96 |
| Partial sums in the core | BF16, more accurate | BFP16, smaller, so a larger tile fits |
| Sums loaded and stored | Every 64 values of K | Every 128 values of K |
| B | Read from DDR again for every 512 rows (256 in `t5_bias`) | Read again for every 768 rows, or mostly kept in the memory tiles |
| Bias and activation | Yes | No |
| Output | BF16 | BFP16 |

Each folder has an `array.py`, which places the cores and moves the data, and a kernel (`.cc`), the code of one
core. Both scripts take the program and the shape in one name, such as `mm_bias_M4608_K3072_N3072` or
`resident_M4608_K3072_N18432`.
