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

Add an image under **First frame (optional)**. The video starts from that image. The image is center-cropped to the output's aspect ratio. Click the preview to open the MP4.

<table>
  <tr>
    <td width="36%" valign="top"><a href="../../assets/examples/beta9/ltx-video-ladybug-input.jpg"><img src="../../assets/examples/beta9/ltx-video-ladybug-input.jpg" width="100%" alt="First frame: a red and black ladybug on a dewy green blade of grass, close up"></a><br><sub><b>First frame</b><br>1024 × 1024</sub></td>
    <td width="64%" valign="top"><a href="../../assets/examples/beta9/ltx-video-ladybug.mp4"><img src="../../assets/examples/beta9/ltx-video-ladybug.webp" width="100%" alt="LTX-Video 2B video made on the NPU from the first frame: the ladybug walks along the dewy blade of grass in soft morning light"></a><br><sub><b>Image to video</b><br>1216 × 704, 121 frames (4.03 s at 30 fps) · seed 42 · 75.5 s on the NPU</sub></td>
  </tr>
</table>

- Prompt: “Macro footage of a small red and black ladybug slowly walking along a dewy green blade of grass, water droplets sparkling in soft morning light, shallow depth of field, gentle breeze”

The same run in the Beta 9 web UI:

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta9/ltx-video-image-to-video.png"><img src="../../assets/examples/beta9/ltx-video-image-to-video.png" width="100%" alt="VigenFlow Studio with LTX-Video 2B and the 1024 × 1024 ladybug first frame. The video preview shows the ladybug on the leaf at 1216 × 704"></a><br><sub><b>Beta 9 web UI</b><br>First frame, custom 1216 × 704 output, seed 42 · E2E runtime 75.52 s</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | **Inference (s)** | Worker wall (s) |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to video | 1216 × 704, 121 frames at 30 fps | – | 10 | 42 | – | 1.54 | – | – | 50.90 | 19.56 | **72.02** | 74.39 |
| Image to video | 1216 × 704, 121 frames at 30 fps | 1216 × 704 | 10 | 42 | – | 1.68 | – | 2.05 | 50.70 | 19.41 | **73.90** | 76.37 |

- Prompt (all rows): “A small realistic penguin waddles across a snowy beach under a blue sky.”
