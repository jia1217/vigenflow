# Wan2.2 5B

[Setup](../../README.md#2-download-a-model-and-start-vigenflow) · [Gallery](../gallery.md)

Select `wan2.2-5B` under **Video**. It makes a video of up to 5 seconds at 24 fps from a prompt, or from a prompt and a first frame. The videos have no sound. Download it once with `prepare_base.exe --only wan2_2_5B` (14.4 GB). On Ubuntu it needs `ffmpeg` to save the MP4.

## Examples

Both videos were made on the NPU with VigenFlow v0.2.4 on Ubuntu, at the default 1280 × 704 and 121 frames (5 s at 24 fps), with 4 steps and seed 42. Times are single runs and include loading the model. Click a preview to open the MP4, which is compressed further here to keep the page small.

### Text to video

<a href="../../assets/examples/v0.2.4/wan2.2-red-panda.mp4"><img src="../../assets/examples/v0.2.4/wan2.2-red-panda.webp" width="100%" alt="Wan2.2 5B video made on the NPU: a red panda walks over a mossy log toward the camera in a misty bamboo forest"></a>

- Prompt: “A red panda walks along a mossy log in a misty bamboo forest, soft morning light, shallow depth of field, natural wildlife documentary footage”
- Time: 3 min 47 s · peak memory 16 GB

### First frame to video

Add an image under **First frame (optional)**. The video starts from that image, which is center-cropped to the video's shape.

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/v0.2.4/wan2.2-sailboat-input.jpg"><img src="../../assets/examples/v0.2.4/wan2.2-sailboat-input.jpg" width="100%" alt="First frame: a small wooden sailboat on a turquoise bay at golden hour, with green cliffs behind it"></a><br><sub><b>First frame</b><br>1280 × 704, made with FLUX.2-klein-4B</sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/v0.2.4/wan2.2-sailboat.mp4"><img src="../../assets/examples/v0.2.4/wan2.2-sailboat.webp" width="100%" alt="Wan2.2 5B video made on the NPU from the first frame: the water ripples around the sailboat and a wake forms along its hull"></a><br><sub><b>Video</b> · 3 min 45 s · peak memory 17 GB</sub></td>
  </tr>
</table>

- Prompt: “The sailboat glides slowly forward across the bay, small waves ripple around the hull, the sail moves gently in the breeze, golden sunlight sparkles on the water”

Describe the motion you want; the image already sets the scene. Movement from a first frame is usually gentle.

## Sizes and times

| Size | Length | Time | Peak memory |
| --- | --- | ---: | ---: |
| 768 × 448 | 2 s (49 frames) | about 33 s | 13 GB |
| 768 × 448 | 5 s (121 frames) | about 75 s | 13 GB |
| 1280 × 704 | 5 s (121 frames) | about 3 min 40 s | 16–18 GB |

These times leave out loading the model, which adds about 3 s.

- Sides are 448 to 1280 pixels, in multiples of 32. Sizes with more pixels than 1280 × 704 allow slightly shorter videos.
- **Stop** works while a video is being made. With **Keep denoising weights loaded** on, the next video with the same size and length starts sooner. A default-size video then uses up to about 22 GB.

## Use the API

Send JSON to `POST /v1/videos/generations`. These commands use port 11285, the Ubuntu package's default. On Windows, use 11283.

```bash
curl http://127.0.0.1:11285/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wan2.2-5B",
    "prompt": "A red panda walks along a mossy log in a misty bamboo forest, soft morning light",
    "size": "768x448",
    "seconds": 2,
    "seed": 42,
    "response_format": "url"
  }'
```

The reply has the address of the MP4 in `data[0].url`. Instead of `seconds`, you can send `num_frames`: 4k + 1, from 5 to 121.

To start from an image, send it as base64 in `image`. This writes the request to a file first, because an image is too long for the command line:

```bash
{ printf '{"model":"wan2.2-5B","size":"768x448","seconds":2,"seed":42,"response_format":"url",'
  printf '"prompt":"The sailboat glides slowly forward across the bay","image":"'
  base64 -w0 sailboat.jpg
  printf '"}'; } > request.json
curl http://127.0.0.1:11285/v1/videos/generations -H "Content-Type: application/json" -d @request.json
```
