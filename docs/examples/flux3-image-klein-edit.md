# FLUX.3 image klein Edit examples

Model ID: `flux3-image-klein-edit` · Editing and upscaling · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

No examples yet.

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image editing | 1024 × 1024 | 1024 × 1024 | **66.71** | 16 | 42 | – | 0.71 | – | 0.94 | 64.00 | 1.08 | 76.94 |

- Image editing prompt: “Change the lighting to warm golden hour. Preserve the subject and composition.”
