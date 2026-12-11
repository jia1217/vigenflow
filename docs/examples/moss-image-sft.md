# MOSS-Image-SFT examples

Model ID: `moss-image-sft` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

No examples yet.

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Output | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 × 1024 | **13.03** | 4 | 42 | turbo4 | 0.36 | – | – | 11.36 | 1.31 | 21.75 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
