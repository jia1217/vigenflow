# Asymmetric tile buffering (ATB)

A BFP16 matrix multiplication with 192 × 128 × 96 tiles, for the blocks of FLUX.2 klein.
The [comparison](../README.md) shows how it differs from `bfp16_acc_bf16`.

Asymmetric tile buffering is the work of Wang et al., [Can Asymmetric Tile Buffering Be Beneficial?](https://doi.org/10.1145/3770743.3804079)
(DAC 2026, [arXiv:2511.16041](https://arxiv.org/abs/2511.16041)). Our kernel keeps the tile size of their configuration 2 and a loop schedule from its
code in [mlir-aie](https://github.com/Xilinx/mlir-aie). We changed the order in which the array computes the blocks of C, so that the memory
tiles can keep part of the weights. The [VigenFlow paper](https://arxiv.org/abs/2612.45582) explains this in section 3.1.1.

One [array](array.py) and one [kernel](mm_bfp.cc) build two programs. They differ in where the weights
stay between two blocks of 768 rows:

| Design | Weights | Shapes M × K × N |
|---|---|---|
| `atb_resident` (partial weight residency, ATB-PR) | Most of them stay in the memory tiles: 20 of 24 K tiles in columns 0–3 and 22 in columns 4–7 | 4608 × 3072 × 18432 and 4608 × 3072 × 3072 |
| `atb_streamed` (weight streaming, ATB-WS) | All are read again for each block | 4608 × 12288 × 3072 |

With [Peano installed](../../README.md#build), build both from the project folder:

```bash
make designs MODEL=flux2_klein_4B DESIGN="atb_resident atb_streamed"
```

The result is in `build/npu/flux2_klein_4B/denoising_files/`. The build checks each instruction file
against the [FLUX.2 klein release](../../release/flux2_klein_4B.sha256).

## Other shapes

Give [array.py](array.py) the mode and the shape in one name:

```bash
mkdir -p build/atb && cd build/atb
python3 ../../npu_designs/gemm/atb_acc_bfp16/array.py streamed_M1536_K1024_N1536 > my_shape.mlir
aiecc --alloc-scheme=basic-sequential --peano="$PEANO_INSTALL_DIR" \
    --get-npu-insts --npu-insts-name=my_shape.bin my_shape.mlir
```

| Mode | M | K | N |
|---|---|---|---|
| `resident` | Multiple of 768, from 1536 to 196608 | 3072 only | Multiple of 768 |
| `streamed` | Multiple of 768, from 768 to 196608 | Multiple of 512 | Multiple of 768 |

`my_shape.bin` runs on the `.xclbin` of the same mode, so the program is not built again. If your
matrix has another size, pad it. The tile size is fixed: a different one also needs a new kernel.
