# MiniMax-H3 examples

Model ID: `minimax-h3` · Video · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

No examples yet.

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to video | 1024 × 576, 124 frames at 24 fps | – | 4 | 42 | LightX2V (prepacked LoRA) | 12.83 | – | – | 333.64 | 65.75 | **413.77** | 420.27 |
| Image to video | 1024 × 576, 124 frames at 24 fps | 1216 × 704 | 4 | 42 | LightX2V (prepacked LoRA) | 17.30 | – | 7.98 | 361.04 | 65.90 | **453.73** | 472.16 |

- Prompt (all rows): “integrated_multimodal_description: A small realistic penguin waddles across a snowy beach under a blue sky. overall_soundscape: Gentle waves and wind. non_diegetic_music: None.”
