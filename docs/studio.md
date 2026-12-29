# Use Studio

Studio is the web UI that opens in your browser when VigenFlow is running. If you haven't installed it yet, see [Get started](get-started.md).

## Edit an image

Choose a model under **Generation**, click **Add reference** and describe the change. Type **@** in the prompt to mention an image. Use the before/after slider to compare the result.

## Make a transparent image

Choose `ming-image-0.2` and start the prompt with `RGBA, 4-channel, transparent background`. See the [sticker example](examples/ming-image-0.2.md#transparent-background).

## Upscale an image

Choose `seedvr2-3B` or `kandinsky-imagesr-2.0` under **Upscaling**, add an image and click **Upscale image**. You don't need a prompt.

- **SeedVR2** makes a square size you pick.
- **Kandinsky** keeps the image's shape. Choose **×1 Enhance**, **×2** or **×4**, and set **Strength** under **Advanced settings**.

## Make a video

Choose `ltx-video-2B`, `wan2.2-5B` or `minimax-h3` in the **Video** group, describe the video and generate. The result is an MP4, with sound for MiniMax-H3.

To start from an image, add it under **First frame (optional)**. MiniMax-H3 also takes an optional **Last frame**.

## Use LoRA styles

Select them in the browser. Ideogram, MiniMax-H3-Image, Ming-Image, SeedVR2-3B and Kandinsky ImageSR 2.0 use base weights only.

To add or remove styles, edit `server_running/exe_models/<model>/loras.jsonc`, then refresh the page. Most Civitai downloads need your API key in that file's `"civitai_token"` field.

::: warning
Remove your API key from `loras.jsonc` before you share the file.
:::

## Speed and memory

- **Keep denoising weights loaded** is on by default, so the next image with the same model, size and LoRAs starts faster. It also works for LTX-Video and Wan2.2 videos of the same size and length. It uses memory between requests: for example, about 8 GB for FLUX.2-klein-4B, 7 GB for Wan2.2 and 3 GB for LTX-Video. Untick it to free the memory after every request. MiniMax-H3-Image doesn't support it and reads its weights for each image.
- **Live preview** is on by default for supported models. You can turn it off in **Advanced settings** without changing the final image.
- If **Keep denoising weights loaded** is on, you can reuse the weights after clicking **Stop**.

## Prompts, saved images and port

- **Reuse a prompt:** save it with **Save as preset**, then type **/** in the prompt box to use it again.
- **Save every image:** add `-k true` to the start command. Images are saved in `server_running/images`.
- **Change the port:** add `--port 11286` on Windows, or run `VGF_PORT=11290 ./start.sh` on Ubuntu.
