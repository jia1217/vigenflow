# Kandinsky ImageSR 2.0

[Setup](../../README.md#2-download-a-model-and-start-vigenflow) · [Gallery](../gallery.md) · [Benchmarks](../benchmark.md)

Select `kandinsky-imagesr-2.0` under **Upscaling**. It enhances an image at its own size (**×1**) or upscales it **×2** or **×4**, keeping its shape. It needs no prompt. Download it once with `prepare_base.exe --only kandinsky_image_sr` (5 GB).

## Upscale a cat photo ×2

1. Select **Add image** and choose a photo. The example uses a 1024 × 704 photo named `cat`.
2. Under **Scale**, choose **×2**. Studio shows the result size: **Output 2048 × 1408**.
3. Open **Advanced settings** and set **Strength** to 2 to stay close to the photo.
4. Click **Upscale image**. Use **Before / after** and drag the divider to compare.

[![Studio comparing the 1024 × 704 cat photo with its 2048 × 1408 ×2 upscale on a before/after slider](../../assets/examples/v0.2.3/kandinsky-before-after.png)](../../assets/examples/v0.2.3/kandinsky-before-after.png)

The pictured run took 27.6 s on Ubuntu with **Keep denoising weights loaded** on.

### Scale and strength

- **×1 Enhance** keeps the size and sharpens the image. **×2** and **×4** multiply both sides.
- The output can be at most 4096 pixels per side. Studio turns off a scale that would go over it.
- **Strength** runs from 0 to 8; the default is 4. Lower levels keep fine text and faces close to the input. Higher levels add more texture to blurry or heavily compressed photos, but small details can change.
- The model works on overlapping 1024 × 1024 output tiles, so the time grows with the output size. One tile takes about 5 s; the 2048 × 1408 output above has six.

## Use the API

Send a multipart request to `POST /v1/images/edits`. The output size is the input size times `scale`.

| Field | Value |
| --- | --- |
| `model` | `kandinsky-imagesr-2.0` |
| `image` | Your photo as a file upload |
| `scale` | `1`, `2` or `4` (default `2`) |
| `creativity` | The strength, `0` to `8` (default `4`) |

For example, with the server on port 11285:

```bash
curl http://127.0.0.1:11285/v1/images/edits \
  -F model=kandinsky-imagesr-2.0 -F image=@cat.png -F scale=2 -F creativity=2 \
  -F response_format=b64_json
```

A scale that would make a side larger than 4096 pixels returns `400 Bad Request`. Instead of `scale`, you can send a square `size` such as `1024x1024`, as for SeedVR2. `GET /v1/models` lists `upscale_factors`, `default_upscale_factor`, `max_upscale_side` and `strength` for the model.
