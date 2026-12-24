# Ming-Image 0.2 Design

[Setup](../../README.md#2-download-a-model-and-start-vigenflow) · [Gallery](../gallery.md)

Select `ming-image-0.2` under **Generation**. It is made for posters, UI drafts and other designs with text, and it can make images with a transparent background. Use a prompt alone to create an image, or add one image to edit it. Download it once with `prepare_base.exe --only ming_image_0_2` (22.5 GB).

## Examples

All examples were made on the NPU with VigenFlow v0.2.4 on Ubuntu, at 1024 × 1024 with 12 steps and seed 42. Times are single runs and include loading the model.

### Poster with text

<a href="../../assets/examples/v0.2.4/ming-poster.jpg"><img src="../../assets/examples/v0.2.4/ming-poster.jpg" width="480" alt="A jazz poster with the headline MIDNIGHT JAZZ, a saxophone player in silhouette in front of a golden crescent moon, a city skyline, and the text Friday 9 PM, Riverside Hall"></a>

- Prompt: “A minimalist music festival poster. A large golden crescent moon over a dark navy city skyline, with a saxophone player in silhouette. Large cream headline text "MIDNIGHT JAZZ" at the top. Smaller text at the bottom: "Friday 9 PM" and "Riverside Hall". Flat vector illustration, grainy print texture, balanced layout.”
- Time: 46 s

Put the words you want in the image in quotation marks, and say where they go.

### Transparent background

<a href="../../assets/examples/v0.2.4/ming-transparent-sticker.png"><img src="../../assets/examples/v0.2.4/ming-transparent-sticker.png" width="480" alt="A sticker of an orange cat in a white spacesuit and round glass helmet, waving one paw, on a transparent background"></a>

- Prompt: “RGBA, 4-channel, transparent background. A cute die-cut sticker of an orange cat astronaut waving one paw, round glass helmet, white outline, flat cartoon illustration.”
- Time: 46 s

Start the prompt with `RGBA, 4-channel, transparent background`. If the background still comes out solid, try another seed.

### Edit the poster

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/v0.2.4/ming-poster.jpg"><img src="../../assets/examples/v0.2.4/ming-poster.jpg" width="100%" alt="Input: the MIDNIGHT JAZZ poster with a golden crescent moon"></a><br><sub><b>Input</b></sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/v0.2.4/ming-poster-edit.jpg"><img src="../../assets/examples/v0.2.4/ming-poster-edit.jpg" width="100%" alt="The edited poster: the headline reads SUNRISE JAZZ and a large orange sun replaces the moon. The saxophone player, skyline and other text are the same"></a><br><sub><b>Edited</b> · 95 s</sub></td>
  </tr>
</table>

1. Under **Generation**, select `ming-image-0.2`, then choose **Add image** and pick the poster.
2. Enter the editing instructions: “Remove the yellow crescent moon completely and put one large round orange sun in its place. Change the headline text to "SUNRISE JAZZ". Keep the saxophone player, the skyline, the other text and the layout unchanged.”
3. Click **Edit image**.

Say what to remove, what to add and what to keep. A first try that only asked to “turn the moon into a bright orange rising sun” added the sun but left the moon in place.

## Sizes and limits

- Generated images can be up to 2048 pixels per side, in multiples of 16. A 2048 × 2048 image takes about 3 min 10 s and 15 GB of memory.
- Editing takes one image, and the result can have up to 1.1 megapixels, such as 1024 × 1024 or 1344 × 768.
- The model always runs 12 steps, and LoRAs are not supported.
- **Live preview**, **Stop** and **Keep denoising weights loaded** work with it.

## Use the API

These commands use port 11285, the Ubuntu package's default. On Windows, use 11283.

Generate an image:

```bash
curl http://127.0.0.1:11285/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ming-image-0.2",
    "prompt": "RGBA, 4-channel, transparent background. A cute die-cut sticker of an orange cat astronaut waving one paw, round glass helmet, white outline, flat cartoon illustration.",
    "size": "1024x1024",
    "seed": 42,
    "response_format": "url"
  }'
```

Edit an image:

```bash
curl http://127.0.0.1:11285/v1/images/edits \
  -F model=ming-image-0.2 -F image=@poster.png \
  -F 'prompt=Change the headline text to "SUNRISE JAZZ". Keep everything else unchanged.' \
  -F size=1024x1024 -F seed=42 -F response_format=url
```

The reply has the address of the PNG in `data[0].url`. Leave out `response_format` to get the image as base64 in `data[0].b64_json`.
