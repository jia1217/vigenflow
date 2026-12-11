# Qwen Image 2.1 Turbo examples

Model ID: `qwen-image-2.1-turbo` · Text-to-image · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery images

1024 × 1024, 8 steps. The prompt is under each image.

<table>
  <tr>
    <td width="33%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_1.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_1.webp" width="100%" alt="A woman winking and making a peace sign, with a white sticker outline on a purple background"></a><br><sub>A photorealistic die-cut sticker of a 28-year-old Scandinavian woman with natural freckles and wind-blown blonde hair. She is looking directly at the camera, winking playfully, and holding up a clear peace sign with her hand. She is wearing a cozy oversized knit sweater. The image is shot on an 85mm lens with hyper-detailed skin texture, fine pores, and realistic studio lighting. The portrait is perfectly encased in a thick, crisp white outer sticker border. Completely isolated on a transparent background, pure alpha channel cutout, no background environment, floating, 8k resolution.</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_2.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_2.webp" width="100%" alt="An illustrated Paris travel journal featuring the Eiffel Tower, a riverside cafe, a compass and a fountain pen"></a><br><sub>Create an open travel journal for Paris, France on a textured surface, featuring a passport page with a fictional decorative PARIS travel stamp and a 3D pop-up watercolor scene of the Eiffel Tower, a stone Seine bridge, rooftops of Montmartre, and a sidewalk cafe. Add a PARIS heading, pressed flowers, and vintage cultural icons around the header. Surround the journal with a metro ticket, a small brass compass, a fountain pen, an old postcard, and a sprig of lavender. Style: handcrafted travel scrapbook, rich watercolor, delicate ink lines, realistic paper texture, soft shadows, layered pop-up depth, nostalgic and elegant. Subject/variable fill: No people in the image.</sub></td>
    <td width="33%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_3.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_3.webp" width="100%" alt="A warmly lit Qwen Coffee storefront with Chinese and English signage and a portrait poster"></a><br><sub>A coffee shop entrance features a chalkboard sign reading "Qwen Coffee 😊 $2 per cup," with a neon light beside it displaying "通义千问". Next to it hangs a poster showing a beautiful Chinese woman, and beneath the poster is written "π≈3.1415926-53589793-23846264-33832795-02384197". Ultra HD, 4K, cinematic composition, Ultra HD, 4K, cinematic composition.</sub></td>
  </tr>
</table>

### Beta 4 web UI

Images from the Beta 4 built-in web UI.

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/qwen-moonlit-portrait.png"><img src="../../assets/examples/beta4/qwen-moonlit-portrait.png" width="100%" alt="An anime character in a black dress standing among flowers under a full moon"></a><br><sub><b>Moonlit anime portrait</b></sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/qwen-gym-portrait.png"><img src="../../assets/examples/beta4/qwen-gym-portrait.png" width="100%" alt="An anime character with blue hair and a navy hoodie sitting in a sunlit gym"></a><br><sub><b>Gym portrait</b><br>Input for the <a href="qwen-image-2.1-turbo-edit.md#beta-4-web-ui">hair-color edit</a></sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Text to image | 1024 × 1024 | – | **31.87** | 8 | 42 | – | 0.31 | – | – | 29.04 | 2.54 | 41.45 |

- Text to image prompt: “A red fox standing in a snowy forest clearing at golden hour.”
