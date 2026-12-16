# MiniMax-H3 examples

Model ID: `minimax-h3` · Video · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

[![VigenFlow Studio generating a video from a first frame with MiniMax-H3, with Sound and Music fields visible](../../assets/examples/v0.2.1/minimax-h3-web-ui.png)](../../assets/examples/v0.2.1/minimax-h3-web-ui.png)

In this v0.2.1 example, MiniMax-H3 animates a first frame at 576 × 896 for 124 frames (5.17 s at 24 fps). Use **Sound** and **Music** to describe the soundtrack.

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to video | 1024 × 576, 124 frames at 24 fps | – | **413.77** | 4 | 42 | LightX2V (prepacked LoRA) | 12.83 | – | – | 333.64 | 65.75 | 420.27 |
| Image to video | 1024 × 576, 124 frames at 24 fps | 1216 × 704 | **453.73** | 4 | 42 | LightX2V (prepacked LoRA) | 17.30 | – | 7.98 | 361.04 | 65.90 | 472.16 |

- Prompt (all rows): “integrated_multimodal_description: A small realistic penguin waddles across a snowy beach under a blue sky. overall_soundscape: Gentle waves and wind. non_diegetic_music: None.”
