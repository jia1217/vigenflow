# LTX-Video 2B examples

Model ID: `ltx-video-2B` · Video · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Text to video

Click the preview to open the MP4.

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta8/ltx-video-penguin.mp4"><img src="../../assets/examples/beta8/ltx-video-penguin.webp" width="100%" alt="LTX-Video 2B video made on the NPU: a small penguin walking across a snowy beach under a blue sky"></a><br><sub><b>Text to video</b><br>1216 × 704, 4 s at 30 fps · 70 s on the NPU<br>A small realistic penguin waddles across a snowy beach toward the camera, natural documentary footage</sub></td>
  </tr>
</table>

### Image to video

Beta 9 web UI screenshot. Add an image under **First frame (optional)**. The video starts from that image. The image is center-cropped to the output's aspect ratio.

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta9/ltx-video-image-to-video.png"><img src="../../assets/examples/beta9/ltx-video-image-to-video.png" width="100%" alt="VigenFlow Studio with LTX-Video 2B and a 1024 × 1024 first frame of a ladybug on a dewy leaf. The video preview shows the ladybug on the leaf at 1216 × 704"></a><br><sub><b>First frame → video</b><br>1024 × 1024 first frame → 1216 × 704, 121 frames (4.03 s at 30 fps) · seed 42 · 75.5 s</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to video | 1216 × 704, 121 frames at 30 fps | – | 10 | 42 | – | 1.54 | – | – | 50.90 | 19.56 | **72.02** | 74.39 |
| Image to video | 1216 × 704, 121 frames at 30 fps | 1216 × 704 | 10 | 42 | – | 1.68 | – | 2.05 | 50.70 | 19.41 | **73.90** | 76.37 |

- Prompt (all rows): “A small realistic penguin waddles across a snowy beach under a blue sky.”
