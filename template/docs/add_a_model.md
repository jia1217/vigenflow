# Add your own model

This guide takes a diffusion transformer (DiT) from its PyTorch weights to an image on the NPU. Z-Image-Turbo is the
example, because it was added the same way: it has its own denoiser, and takes its text encoder layers, VAE decoder and
all its NPU arrays and kernels from the FLUX models.

You write C++ for the parts that are special to your model. You may not need any new NPU code.

1. [Check that the model fits](#1-check-that-the-model-fits)
2. [Copy the closest model](#2-copy-the-closest-model)
3. [Choose the matrix shapes](#3-choose-the-matrix-shapes)
4. [Build the NPU programs](#4-build-the-npu-programs)
5. [Convert the weights](#5-convert-the-weights)
6. [Write the stages](#6-write-the-stages)
7. [Compare with the original](#7-compare-with-the-original)
8. [Add the server and downloads](#8-add-the-server-and-downloads)

Before you start, make one image with Z-Image by following the [main README](../README.md). You then know that your NPU,
driver and compiler work.

## 1. Check that the model fits

| Part | Works with the existing designs | Needs more work |
|---|---|---|
| Attention | Heads of 128 channels, 1 to 48 heads | Another head size needs a new array and kernel |
| Linear layers | Any size, padded to the steps in [part 3](#3-choose-the-matrix-shapes) | |
| Normalization, activation, rotary embedding | Any. They run on the CPU, except that some designs can apply SiLU or GELU | AVX-512 code, if yours is not here yet |
| Text encoder | Qwen3-4B, CLIP-L and T5-XXL | Another encoder is a port of its own, but can use the same matrix designs |
| VAE decoder | The FLUX.1 VAE (16 channels) and the FLUX.2 VAE (32 channels) | Another VAE needs new C++ code, and often new designs |
| Image size | 16 to 2048 pixels per side, in steps of 16 | |

Z-Image has 30 heads of 128 channels, a Qwen3-4B text encoder and the FLUX.1 VAE, so everything fits.

One process can open 16 NPU programs at a time.

## 2. Copy the closest model

| Your denoiser | Start from |
|---|---|
| Separate blocks for text and image, then joint blocks | [flux1_schnell](../models/flux1_schnell/) or [flux2_klein_4B](../models/flux2_klein_4B/) |
| One kind of block for all tokens | [z_image_turbo](../models/z_image_turbo/) |
| Image editing with reference images | [flux2_klein_4B](../models/flux2_klein_4B/) |

```bash
mkdir models/my_model
cp -r models/z_image_turbo/{Makefile,include,src,loras.jsonc} models/my_model/
```

Then edit [model.hpp](../models/z_image_turbo/include/model.hpp) in your copy. It holds what the shared code needs to
know: the folder name, title, default prompt, steps, weight folders, latent format and memory needs. Set `folder` to
`my_model`. Remove the entries of `loras.jsonc`, because those LoRAs are for Z-Image.

`make worker MODEL=my_model` should already compile. From here on, change one stage at a time.

## 3. Choose the matrix shapes

A linear layer is a matrix product C = A × B of size M × K × N. M counts tokens, K is the number of input channels and N
the number of output channels. List every linear layer of your model, then round its shape up to what a design takes:

| Design | Format | M | K | N | Use it for |
|---|---|---|---|---|---|
| `mm_nk512` | BFP16 | Multiple of 512 | Multiple of 512 | Multiple of 1024 | Q, K, V, output and MLP layers of the blocks |
| `proj` | BF16 | Multiple of 256 | Multiple of 64 | Multiple of 512 | Input and output projections, timestep MLP, modulation |

Neither of them adds a bias. Z-Image adds it on the CPU, with `add_bias` in
[denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp). The [GEMM guide](../npu_designs/gemm/README.md) describes the
two other choices: `mm_bias`, with a bias and an activation, and ATB, which is faster for large layers.

For Z-Image this gives:

| Layer | Real K × N | Padded K × N |
|---|---|---|
| Q, K, V, output | 3840 × 3840 | 4096 × 4096 |
| MLP up and gate | 3840 × 10240 | 4096 × 10240 |
| MLP down | 10240 × 3840 | 10240 × 4096 |
| Image tokens | 64 × 3840 | 64 × 4096 |

- **M in the blocks** depends on the image size. Build each shape once with M = 4608. When the program starts,
  `runtime_shapes::rows` writes the real number of rows into the instructions.
- **M in a projection** is fixed. `RowChunks` splits a longer input into runs of 4096 rows.
- **Attention** needs no new shape. `Attention24` takes the number of tokens and heads. Despite its name, it is not
  limited to 24 heads.

[npu_programs.cpp](../models/z_image_turbo/src/npu_programs.cpp) uses all three.

## 4. Build the NPU programs

[Install the compiler](../npu_designs/README.md#build) first. As an example, take a model with 2048 channels, an MLP of
8192 and 64 input channels.

**1. Add the designs** to `DESIGNS` in [designs.py](../npu_designs/designs.py). They use the existing arrays and kernels:

```python
    'my_model_nk512': Design(
        'gemm/bfp16_acc_bf16/array.py', 'gemm/bfp16_acc_bf16/mm_own.cc',
        ('denoising_files/xclbins/mm_nk512.xclbin',),
        shapes('denoising_files', 'mm_nk512_M4608_K2048_N2048', 'mm_nk512_M4608_K2048_N8192',
               'mm_nk512_M4608_K8192_N2048')),
    'my_model_projection': projection('proj_M4096_K64_N2048'),
```

A complete model has more projections, and the shapes of its text encoder. `z_image_nk512` and `z_image_projection` show
a full list.

**2. Add the model** to `MODELS` in the same file, with the designs that it shares:

```python
    'my_model': (
        'my_model_nk512', 'my_model_projection', 'attention',
        'conv_512', 'conv_256', 'conv_128', 'shortcut', 'pointwise'),
```

**3. Add the projection shapes** to [schedules.py](../npu_designs/instructions/schedules.py): `(4096, 64, 2048)` to the
list under `'projection'`, and `'my_model_projection': 'projection'` to `FAMILIES`.

**4. Record the checksums.** The build compares every instruction file with `npu_designs/release/<model>.sha256`, so a new
model needs that file first. This script copies the lines of the shared designs from Z-Image, then compiles each new
shape and adds its checksum. Run it from the project folder:

```bash
set -e
list=$PWD/npu_designs/release/my_model.sha256
grep -E 'attention_runtime_files|vae_runtime_files' npu_designs/release/z_image_turbo.sha256 |
    sed 's/z_image_turbo/my_model/' > "$list"
mkdir -p build/new_shapes && cd build/new_shapes
record() {  # array script, shape
    python3 "../../npu_designs/$1" "$2" > "$2.mlir"
    aiecc --alloc-scheme=basic-sequential --peano="$PEANO_INSTALL_DIR" \
        --get-npu-insts --npu-insts-name="$2.bin" "$2.mlir"
    echo "$(sha256sum < "$2.bin" | cut -d' ' -f1)  models/all_npu_files/my_model/denoising_files/insts/$2.txt" >> "$list"
}
record gemm/bfp16_acc_bf16/array.py mm_nk512_M4608_K2048_N2048
record gemm/bfp16_acc_bf16/array.py mm_nk512_M4608_K2048_N8192
record gemm/bfp16_acc_bf16/array.py mm_nk512_M4608_K8192_N2048
record denoiser/input_projection/array.py proj_M4096_K64_N2048
```

Save it as a file and run it with `bash`, so that `set -e` does not close your terminal. These checksums only show that
later builds give the same files. They do not show that the shape is right. [Part 7](#7-compare-with-the-original) does.

**5. Build and install:**

```bash
make check-designs
make designs MODEL=my_model JOBS=4
make install-designs MODEL=my_model
```

## 5. Convert the weights

`make weights` downloads weights that are already converted. For a new model you convert them yourself, into
`models/all_model_weights/my_model/`. There are two formats:

| File | Format | Used by |
|---|---|---|
| `<name>_weight_BFP.bin` | BFP16, padded, in the order in which the NPU reads it | `mm_nk512` |
| `<name>_bf16_u16.bin` | BF16, not padded | `proj`, and the norms and biases that the CPU uses |

`<name>` is the PyTorch name with underscores instead of dots. PyTorch stores a linear weight as [N, K]:

- **BFP16:** pass the weight to `pack_b` as it is.
- **BF16:** transpose it to [K, N] first. The C++ code adds the padding when it loads the file.

```python
import numpy as np

def pack_b(weight, k_multiple=512):
    """Linear weight [N, K] in float32 -> the bytes of <name>_weight_BFP.bin."""
    n, k = weight.shape
    N, K = -(-n // 1024) * 1024, -(-k // k_multiple) * k_multiple
    padded = np.zeros((N, K), np.float32)
    padded[:n, :k] = weight
    # Eight K values share the largest exponent. Round each one to the nearest step.
    v = padded.reshape(N, K // 8, 8)
    exponent = ((v.view(np.uint32) >> 23) & 0xFF).max(-1)
    steps = np.rint(np.ldexp(v.astype(np.float64), (133 - exponent.astype(np.int32))[..., None]))
    blocks = np.empty((N, K // 8, 9), np.uint8)
    blocks[..., 0] = exponent
    blocks[..., 1:] = steps.clip(-128, 127).astype(np.int8).view(np.uint8)
    # Order: column of cores, 1024 values of N, 64 values of K, 16 rows, K block, row.
    b = blocks.reshape(N // 1024, 8, 8, 16, K // 64, 8, 9)
    return b.transpose(1, 0, 4, 2, 5, 3, 6).tobytes()
```

This order is for the designs of `bfp16_acc_bf16`. ATB uses another
one, in [atb_layout.hpp](../models/flux2_klein_4B/include/denoiser/atb_layout.hpp).

The text encoder and VAE have their own file names. If your model uses the same ones as an existing model, use its
converted files. Check that the license allows it.

## 6. Write the stages

Work in the order in which an image is made. The `.cpp` files are in `src/`, the headers in `include/`.

| File | What to change | In Z-Image |
|---|---|---|
| `npu_programs.cpp` | Open your programs, with the shapes of part 3 | One `block` for each token count: caption, image and both |
| `text_encoder.cpp` | Chat template, and the layers whose output you need | The output of layer 35 of Qwen3-4B |
| `weights.cpp` | The small tables for the CPU | The RMSNorm scales |
| `denoiser_setup.cpp` | File names, buffers, and the axes of the rotary embedding | Axes of 32, 48 and 48 channels, theta 256 |
| `modulation.cpp` | Noise schedule and timestep embedding | Computed once for every number of steps |
| `denoiser.cpp` | The blocks and the step loop | `run_block` runs all 34 blocks |
| `preview.cpp` | Live preview of the image. Leave it for last | |

**Start with one block.** `run_block` in [denoiser.cpp](../models/z_image_turbo/src/denoiser.cpp) shows the pattern:

```cpp
launch(npu.qkvo, s.a, w.k, s.k, "K", [&] {
    pack_q(s.c.data(), norms.q.data(), t.rope_cos, t.rope_sin, tokens, t.attention.q.data());
});
```

The NPU computes K while the CPU prepares Q for the attention. Write the block without this overlap first, and add it
when the result is right.

- Call `sync_to_device` after the CPU writes a buffer, and `sync_from_device` before it reads one.
- Set the padding of the inputs to zero.
- The noise schedule and the sign of the velocity differ between models. Take both from the original code.
- The build uses `-ffast-math`, so moving CPU code can change the last bits of an image.

**VAE decoder.** Set `latent_format` in `model.hpp`. For a FLUX.1 or FLUX.2 VAE with other file names, add a format to
[latent_format.hpp](../models/common/include/vae_decoder/latent_format.hpp) and the names to
[vae_weights.hpp](../models/common/include/vae_decoder/vae_weights.hpp), as Z-Image does.

## 7. Compare with the original

Save the tensors of the PyTorch model for one prompt, and compare them in this order. Feed each stage the **original**
input, so that an error in one stage does not hide in the next:

1. Text features
2. Image and text tokens after the input projections
3. Q, K, V, attention and MLP of the first block
4. The output of the last block, and the velocity of the first step
5. The latent after the last step
6. The image

Use the relative error, `norm(npu - original) / norm(original)`. It does not reach zero, because BFP16 rounds. A sudden
jump is a bug:

| What you see | Look at |
|---|---|
| Error near 1 or higher after one matrix product | Weight order, transposed weight, or the wrong K and N |
| Good at first, wrong in the last rows | Padding, or the number of rows |
| Good Q, K and V, but wrong attention | Rotary embedding, or the norms of Q and K |
| Each block is good, but the image is noise | Noise schedule, or the sign of the velocity |
| Different results from run to run | A missing `sync`, or a buffer that is still in use |

Then make images at several sizes, including one that is not square. Use the same starting noise as the original.

## 8. Add the server and downloads

`run.exe` needs none of this.

| To add | Edit |
|---|---|
| The model in the web page | The `models` list in [server_config.cpp](../tools/server/src/server_config.cpp) |
| `make weights` | [prepare_models.jsonc](../tools/weights/prepare_models.jsonc), after you upload the converted weights |
| LoRA | `Arch` and its names in [lora_bfp_merge.hpp](../models/common/include/worker/lora_bfp_merge.hpp) |
| The CPU tests | The model list in [test_source.sh](../tools/test_source.sh) |

To share your model, open a pull request. [CONTRIBUTING.md](../CONTRIBUTING.md) lists the checks. Add a page like
[z_image_turbo.md](z_image_turbo.md) with the shapes, the image size and time you measured, and the license of the model.
