# FLUX.2-klein-4B Edit examples

Model ID: `flux2-klein-4B-edit` · Editing and upscaling · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Multi-reference editing

Beta 7 web UI screenshot.

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta7/flux2-edit-multi-reference.png"><img src="../../assets/examples/beta7/flux2-edit-multi-reference.png" width="100%" alt="VigenFlow Studio with FLUX.2-klein-4B Edit and three reference images: a cartoon rabbit, a duck in a brown jacket, and a duck wearing sunglasses. The before/after view shows the rabbit wearing the brown jacket and black sunglasses"></a><br><sub><b>3 reference images</b><br>1024 × 1024 · 65 s</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image editing | 1024 × 1024 | 1024 × 1024 | **17.24** | 4 | 42 | – | 0.38 | – | 0.89 | 14.84 | 1.14 | 25.32 |

- Image editing prompt: “Change the lighting to warm golden hour. Preserve the subject and composition.”
