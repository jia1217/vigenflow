# BFP16 matrix multiplication

C = A × B with 128 × 64 × 128 tiles. It runs the linear layers of the text encoders of
FLUX.1, FLUX.2 and Z-Image, and the block layers of the FLUX.1 and Z-Image denoisers. The inputs are BFP16. The output is BF16.
[ATB](../README.md) is the other design.

One [array](array.py) and one [kernel](mm_own.cc) build five designs:

| Design | Rows of cores | Bias | Activation | Used by |
|---|---|---|---|---|
| `clip_nk256` | 4 | No | None | CLIP-L |
| `qwen3_nk512` | 4 | No | None or SiLU, one instruction file for each | Qwen3 in FLUX.2 |
| `z_image_nk512` | 4 | No | None or SiLU, one instruction file for each | Qwen3 and the 34 transformer blocks in Z-Image |
| `t5_bias` | 2 | Yes | None | T5-XXL and the modulation layers |
| `block_gemm` | 4 | Yes | None, SiLU or GELU, chosen by the host for each call | The 57 transformer blocks of FLUX.1 |

`t5_bias` has two rows of cores because its layers have only 256 rows. `clip_nk256` and the two `nk512` designs
differ in how many values of K the memory tiles hold at once: 256 or 512.

## How it works

**One pass.** The array has eight columns. Each core computes one 128 × 128 tile of C, so four rows of cores
compute 512 × 1024 values at a time, and two rows compute 256 × 1024.

**Data movement**

| Matrix | Path | Read from DDR |
|---|---|---|
| A | One 128-row slab per row of cores, sent to all eight columns | Again for every 1024 columns of C |
| B | One 128-column part per column, sent to all its cores | Again for every 512 rows of C (256 with two rows of cores) |
| C | From each core through the memory tile of its column | Written once |

The memory tiles hold two buffers each for A and B: one fills while the other is sent. They do not keep B
for the next rows.

**Inside a core**

1. Start the C tile from the bias. Without a bias, the first K tile overwrites C.
2. For each of the K / 64 tiles of B, multiply four 32-row chunks of A and add the result to C.
3. Apply the activation, then send C.

The partial sums stay in **BF16** between K tiles. The kernel works on 2 × 2 groups of 8 × 8 blocks, and
loads and stores the sums of each group once for every 64 values of K.

| Core memory (64 KB) | Size |
|---|---|
| A, two 32 × 64 chunks | 2 × 2.25 KB |
| B, two 64 × 128 tiles | 2 × 9 KB |
| C, one 128 × 128 tile | 32 KB |

**Settings from the host.** The runtime sequence writes the loop counts, the activation and the bias into the
cores before each call. The instruction files hold placeholders for the bias, and for the activation of
`block_gemm`. The host replaces them.

## Shapes

| Design | Shapes M × K × N |
|---|---|
| `clip_nk256` | 512 × 768 × 1024, 512 × 768 × 3072, 512 × 3072 × 1024 |
| `qwen3_nk512` | 512 × 2560 × 1024, 512 × 2560 × 4096, 512 × 2560 × 10240, 512 × 4096 × 3072, 512 × 9728 × 3072 |
| `z_image_nk512` | The shapes of `qwen3_nk512`, and 4608 × 4096 × 4096, 4608 × 4096 × 10240, 4608 × 10240 × 4096 |
| `t5_bias` | 256 × 4096 × 4096, 256 × 4096 × 10240, 256 × 10240 × 4096, 256 × 3072 × 6144, 256 × 3072 × 9216 |
| `block_gemm` | 4608 × 3072 × 3072, 4608 × 3072 × 12288, 4096 × 12288 × 3072, 4608 × 15360 × 3072 |

With [Peano installed](../../README.md#build), build them from the project folder:

```bash
make designs DESIGN="clip_nk256 t5_bias block_gemm"
make designs MODEL=z_image_turbo DESIGN=z_image_nk512
```

### Other shapes

Give [array.py](array.py) the program and the shape in one name:

```bash
mkdir -p build/gemm && cd build/gemm
python3 ../../npu_designs/gemm/bfp16_acc_bf16/array.py mm_bias_M1024_K1024_N2048 > my_shape.mlir
aiecc --alloc-scheme=basic-sequential --peano="$PEANO_INSTALL_DIR" \
    --get-npu-insts --npu-insts-name=my_shape.bin my_shape.mlir
```

| Name starts with | Design | M | K | N |
|---|---|---|---|---|
| `mm_nk256` | `clip_nk256` | Multiple of 512 | Multiple of 256 | Multiple of 1024 |
| `mm_nk512` | `qwen3_nk512`, `z_image_nk512` | Multiple of 512 | Multiple of 512 | Multiple of 1024 |
| `mm_bias_m128r2` | `t5_bias` | Multiple of 256 | Multiple of 512 | Multiple of 1024, at most 12288 |
| `mm_bias` | `block_gemm` | Multiple of 512 | Multiple of 512 | Multiple of 1024, at most 12288 |

`my_shape.bin` runs on the `.xclbin` of the same design, so the program is not built again. The host must
still fill in the bias.
