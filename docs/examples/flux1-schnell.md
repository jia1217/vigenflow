# FLUX.1-schnell examples

Model ID: `flux1-schnell` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery images

1024 × 1024, v0.2.0 Beta 2 default settings (4 steps, seed 42). The prompt is under each image.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_1.jpg"><img src="../../assets/gallery/flux1_1.jpg" width="100%" alt="A reading nook with a sleeping orange cat"></a><br><sub>A cozy reading nook by a rain-streaked window, warm lamp light, stacks of old books, a sleeping orange cat curled up on a knitted blanket, cinematic photo</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_2.jpg"><img src="../../assets/gallery/flux1_2.jpg" width="100%" alt="A red fox in a snowy forest at sunrise"></a><br><sub>A red fox standing in a snowy pine forest at sunrise, soft golden light, its breath visible in the cold air, wildlife photography</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_3.jpg"><img src="../../assets/gallery/flux1_3.jpg" width="100%" alt="A watercolor lighthouse on a rocky island"></a><br><sub>A watercolor painting of a small lighthouse on a rocky island, seagulls overhead, pastel sunset sky</sub></td>
  </tr>
</table>

### Beta 4 web UI

Screenshots of the Beta 4 built-in web UI.

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/flux1-figure.png"><img src="../../assets/examples/beta4/flux1-figure.png" width="100%" alt="A figure-style character with silver hair, a red coat and a rose-trimmed hat in a snowy setting"></a><br><sub><b>Figure-style portrait</b></sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/flux1-asian-mix.png"><img src="../../assets/examples/beta4/flux1-asian-mix.png" width="100%" alt="VigenFlow UI with FLUX.1-schnell and Asian Mix LoRA selected, showing a portrait outside a temple"></a><br><sub><b>Asian Mix LoRA / LoKr</b><br>832 × 1216</sub></td>
  </tr>
</table>

### Beta 4 custom sizes

Saved Beta 4 outputs at non-square sizes. Their prompts, seeds and LoRA settings were not recorded. Each links to the same image shown in the Beta 4 web UI.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_beta4/ui_1.png"><img src="../../assets/gallery/flux1_beta4/1_1216x832.png" width="100%" alt="An angel with a halo and armor holding a kitten in the rain"></a><br><sub>832 × 1216</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_beta4/ui_2.png"><img src="../../assets/gallery/flux1_beta4/2_832x1216.png" width="100%" alt="A jewel-encrusted ladybug on pink crystal"></a><br><sub>1216 × 832</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/flux1_beta4/ui_3.png"><img src="../../assets/gallery/flux1_beta4/3_768x1024.png" width="100%" alt="A fashion sketch of a woman in a flowing cream gown"></a><br><sub>1024 × 768</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | 1024 × 1024 | – | **18.62** | 4 | 0 | – | 0.86 | – | – | 16.68 | 1.08 | 32.57 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
