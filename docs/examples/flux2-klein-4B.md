# FLUX.2-klein-4B examples

Model ID: `flux2-klein-4B` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery images

1024 × 1024, v0.2.0 Beta 2 default settings (4 steps, seed 42). The prompt is under each image.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux2_1.jpg"><img src="../../assets/gallery/flux2_1.jpg" width="100%" alt="A cafe chalkboard that says FRESH COFFEE"></a><br><sub>A cafe chalkboard sign that says "FRESH COFFEE" in hand-lettered white chalk, a steaming cup of coffee beside it, warm morning light</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux2_2.jpg"><img src="../../assets/gallery/flux2_2.jpg" width="100%" alt="A ladybug on a dewy leaf"></a><br><sub>Macro photo of a dew-covered green leaf with a tiny ladybug, shallow depth of field, soft morning light</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux2_3.jpg"><img src="../../assets/gallery/flux2_3.jpg" width="100%" alt="Paper-cut art of a koi among lotus flowers"></a><br><sub>Paper-cut art of a koi fish swimming among lotus flowers, layered colored paper, soft shadows between the layers</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | 1024 × 1024 | – | 4 | 42 | – | 0.44 | – | – | 6.08 | 1.13 | **7.66** | 17.79 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
