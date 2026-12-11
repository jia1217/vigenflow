# Qwen Image 2.1 Turbo Edit examples

Model ID: `qwen-image-2.1-turbo-edit` · Editing and upscaling · [All models](../gallery.md) · [Benchmark summary](../benchmark.md)

## Examples

### Gallery edits

1024 × 1024, 8 steps. All three edits start from the first <a href="krea2-turbo.md">Krea 2 Turbo</a> gallery image. The prompt is under each edit.

<table>
  <tr>
    <td width="25%" valign="top"><a href="../../assets/gallery/krea2_1.jpg"><img src="../../assets/gallery/krea2_1.jpg" width="100%" alt="Input: a young woman holding a purple bellflower in a sunlit forest"></a><br><sub><b>Input image</b></sub></td>
    <td width="25%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_edit_1.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_edit_1.webp" width="100%" alt="The same woman shown full length in her white dress and shoes on a forest path"></a><br><sub>生成这个角色的全身照</sub></td>
    <td width="25%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_edit_2.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_edit_2.webp" width="100%" alt="The same woman redrawn as a full-color manga illustration"></a><br><sub>Transform the person in the reference photo into a full-color Japanese manga character. Preserve their recognizable identity, including face shape, hairstyle, distinctive facial features, apparent age, and expression. Keep the original pose, clothing, accessories, and camera angle. Retain the photo’s skin tone, eye color, hair color, and clothing colors. Use crisp ink outlines, varied line weight, expressive eyes, carefully drawn hair strands, and polished cel shading with soft highlights. Preserve the original lighting and overall color palette. Simplify the background into a colored manga illustration while retaining the setting. Maintain natural anatomy and subtle facial stylization so the result clearly looks like the same person. Create a professional manga illustration with rich, balanced colors and no text or speech bubbles.</sub></td>
    <td width="25%" valign="top"><a href="../../assets/gallery/qwen_image_2_1_turbo_edit_3.webp"><img src="../../assets/gallery/qwen_image_2_1_turbo_edit_3.webp" width="100%" alt="The same woman with her white dress changed to pink"></a><br><sub>把她的裙子换成粉色</sub></td>
  </tr>
</table>

### Multi-reference editing

Beta 7 web UI screenshot.

<table>
  <tr>
    <td width="100%" valign="top"><a href="../../assets/examples/beta7/qwen-edit-multi-reference.png"><img src="../../assets/examples/beta7/qwen-edit-multi-reference.png" width="100%" alt="VigenFlow Studio with Qwen Image 2.1 Turbo Edit and three reference images: a cartoon rabbit, a duck in a brown jacket, and a duck wearing sunglasses. The before/after view shows the rabbit wearing the brown jacket and black sunglasses"></a><br><sub><b>3 reference images</b><br>1024 × 1024 · 84 s (Beta 6: 93 s)<br>The rabbit from image 1 wears the outfit from image 2 and the sunglasses from image 3.</sub></td>
  </tr>
</table>

### Beta 4 web UI

Before/after views in the Beta 4 built-in web UI. The prompt is under each screenshot.

<table>
  <tr>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/qwen-edit-hair-color.png"><img src="../../assets/examples/beta4/qwen-edit-hair-color.png" width="100%" alt="VigenFlow Qwen editing UI comparing an anime character's original blue hair with the edited red hair"></a><br><sub><b>Hair-color change · Consistency LoRA</b><br>1216 × 832<br>Change the girl's hair color to red.</sub></td>
    <td width="50%" valign="top"><a href="../../assets/examples/beta4/qwen-edit-realistic-style.png"><img src="../../assets/examples/beta4/qwen-edit-realistic-style.png" width="100%" alt="VigenFlow Qwen editing UI comparing an anime-style winged character holding a kitten with a more realistic version"></a><br><sub><b>Anime-to-realistic style conversion</b><br>832 × 1216<br>Convert the anime style in the image into a realistic style.</sub></td>
  </tr>
</table>

## Benchmark

One run on the Beta 9 package. Settings and timing definitions are in the [benchmark summary](../benchmark.md).

| Task | Output | Input | **Inference (s)** | Steps | Seed | LoRA | Text encoder (s) | Vision encoder (s) | VAE encoder (s) | Denoising (s) | VAE decoder (s) | Worker wall (s) |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image editing | 1024 × 1024 | 1024 × 1024 | **43.68** | 8 | 42 | – | 1.62 | 1.46 | 1.88 | 36.16 | 2.59 | 57.07 |

- Image editing prompt: “Change the lighting to warm golden hour. Preserve the subject and composition.”
