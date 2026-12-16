# Ideogram 4.6 dev

[Setup](../../README.md#2-download-a-model-and-start-vigenflow) · [Gallery](../gallery.md) · [Benchmarks](../benchmark.md)

Select `ideogram-4.6-dev` under **Generation**. Use a prompt alone to create an image or add 1–10 references to edit. Both tasks use the same `ideogram_4_6_dev` download. It includes the FLUX.2 Klein VAE.

## Edit a cat photo

1. Select **Add reference** and choose a cat photo. The example uses a 1024 × 704 photo named `cat`.
2. Leave **Input limit** on **Auto**. For the pictured run, the output was 1024 × 704, with seed `2018593418` and 12 steps.
3. Under **Editing instructions**, enter “turn the cat to the orange one” and click **Edit image**.
4. Watch the fur change color with **Live preview** enabled under **Advanced settings**. Click **Stop** to revise the prompt, or wait for the finished PNG.

[![Studio at step 7 of 12, showing the original cat on the left and a rough orange cat preview on the right](../../assets/examples/v0.2.2/ideogram-live-preview.png)](../../assets/examples/v0.2.2/ideogram-live-preview.png)

The screenshot shows an intermediate frame after 26 seconds. Studio replaces it with the finished image when the run completes.

### Size and reference limits

- Choose 1, 4, 8 or 12 steps. The default is 12.
- Output sides run from 256 to 2048 pixels in multiples of 16. The longer side can be at most six times the shorter side.
- Each 32 × 32 block of a reference costs one token. The photo above uses 32 × 22 = 704 tokens. All references share 20,480 tokens. **Auto** reduces the largest images first to fit the budget.

## Stream a preview

Start VigenFlow and use the server address shown in Studio. Check `GET /v1/models` for `supports_preview`. The port in the screenshot is specific to that session.

To generate from text with up to three previews, send this JSON body to `POST /v1/images/generations`.

```json
{
  "model": "ideogram-4.6-dev",
  "prompt": "A red fox standing in a snowy forest clearing at golden hour.",
  "size": "1024x1024",
  "steps": 12,
  "seed": 42,
  "stream": true,
  "partial_images": 3
}
```

To try the cat edit, send a multipart request to `POST /v1/images/edits`. Use these fields to request a preview after each intermediate step.

| Field | Value |
| --- | --- |
| `model` | `ideogram-4.6-dev` |
| `image` | Your cat photo as a file upload |
| `prompt` | `turn the cat to the orange one` |
| `size` | `1024x704` |
| `seed` | `2018593418` |
| `steps` | `12` |
| `stream` | `true` |
| `preview` | `{"interval":1,"size":512}` |

The stream carries JPEG previews in `image_generation.partial_image` or `image_edit.partial_image` events. Read the final image from `image_generation.completed` or `image_edit.completed`. Existing clients can still send `ideogram-4.6-dev-edit` for edits.

## Benchmark

At 12 steps on a Ryzen AI 9 HX 370 running Ubuntu, VigenFlow v0.2.2 took **55.95 s** to generate a 1024 × 1024 image and **69.69 s** to edit one [1024 × 1024 reference](../../assets/gallery/flux2_1.jpg). These are single inference runs with seed 42. See the [benchmark summary](../benchmark.md) for the prompts and total times including startup and loading.
