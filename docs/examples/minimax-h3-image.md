# MiniMax-H3-Image

Model IDs: `minimax-h3-image` and `minimax-h3-image-edit` · Generation and editing · [All models](../gallery.md)

MiniMax-H3-Image makes large, detailed images of about 4 to 16 megapixels in six steps, and edits one or two images. It needs VigenFlow v0.2.5 or later.

> **Check the license first.** The [MiniMax-H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE) grants no rights in the United States, the European Union, the United Kingdom or South Korea, and it doesn't allow using the images there. If you are in one of these places, [get a license from MiniMax](https://platform.minimax.io/console/license) before you use the model. It is not the MiniMax-H3 license. See [MODEL_LICENSES.md](../../MODEL_LICENSES.md) for the commercial terms.

## Download

VigenFlow doesn't distribute these weights. The downloader shows the licenses, asks you to type `I agree`, then reads the official files from Hugging Face and converts them on your PC.

Windows (PowerShell):

```powershell
.\prepare\prepare_base.exe --only minimax_h3_image
```

Ubuntu:

```bash
prepare/prepare_base.exe --only minimax_h3_image
```

| | Read from Hugging Face | Disk space |
| --- | ---: | ---: |
| MiniMax-H3 is already installed | about 41 GB | 24 GiB |
| MiniMax-H3-Image alone | about 93 GB | 64 GiB |

Keep the weights on a fast SSD. The model reads them during the whole run, so a slow drive makes it slower.

## Make an image

Choose `minimax-h3-image` under **Generation**. Describe the subject, the setting, the light and the camera in detail, in English, and put any text for the image in quotation marks. Short prompts give weaker images.

The default size is 2048 × 2048. Sides can be 512 to 4736 pixels, in multiples of 32. The model wasn't made for images below about 4 megapixels. **Live preview** and **Stop** work with it.

The same prompt and seed can sometimes give a slightly different image.

## Edit an image

Add one or two images, up to 2048 pixels per side. In the prompt, call them `<Picture 1>` and `<Picture 2>`, and describe the whole result: what stays the same and what changes.

Photos taken with a phone can appear sideways, because the model ignores the rotation stored in the file. Rotate and save them first.

## Speed and memory

Single runs of the model on a Ryzen AI 9 HX 370 with 32 GB of memory and Ubuntu. Times include reading the weights.

| Task | Output | Input images | Time | Peak memory |
| --- | --- | --- | ---: | ---: |
| Generate | 2048 × 2048 | – | 59 s | 2.5 GB |
| Generate | 4736 × 3552 | – | 281 s | 5.1 GB |
| Edit | 2048 × 2048 | 1024 × 1024 | 115 s | 3.7 GB |
| Edit | 4096 × 4096 | 1024 × 1024 | 360 s | 5.8 GB |
| Edit | 2048 × 2048 | 1024 × 1024 and 1800 × 1300 | 181 s | 4.9 GB |
