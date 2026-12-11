# Z-Image-Turbo examples

Model ID: `z-image-turbo` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery images

1024 × 1024, v0.2.0 Beta 2 default settings (4 steps, seed 42). The prompt is under each image.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/zimage_1.jpg"><img src="../../assets/gallery/zimage_1.jpg" width="100%" alt="Portrait of an elderly fisherman"></a><br><sub>Portrait photo of an elderly fisherman with a weathered face and a knitted wool cap, harbor in the background, overcast natural light, 85mm lens</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/zimage_2.jpg"><img src="../../assets/gallery/zimage_2.jpg" width="100%" alt="A neon OPEN LATE sign in a ramen shop window"></a><br><sub>A neon sign reading "OPEN LATE" glowing in the window of a small ramen shop on a rainy street at night, reflections on the wet pavement</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/zimage_3.jpg"><img src="../../assets/gallery/zimage_3.jpg" width="100%" alt="A bowl of fruit salad on marble"></a><br><sub>A bowl of fresh fruit salad on a white marble countertop, top-down food photography, bright natural light</sub></td>
  </tr>
</table>

### Beta 4 LoRA styles

Screenshot of the Beta 4 built-in web UI.

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta4/z-image-anime.png"><img src="../../assets/examples/beta4/z-image-anime.png" width="100%" alt="VigenFlow UI with Z-Image-Turbo and Anime Style LoRA selected, showing a character leaning on a retro television"></a><br><sub><b>Anime Style LoRA</b><br>768 × 1344 · 8 steps</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | 1024 × 1024 | – | **18.46** | 4 | 42 | – | 0.60 | – | – | 16.72 | 1.12 | 34.22 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
