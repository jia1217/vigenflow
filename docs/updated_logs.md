# Update Logs

[← Back to VigenFlow](../README.md)

The main changes in each VigenFlow release, newest first. Select a version to see its full release notes and downloads. Times are approximate, for one 1024 × 1024 image on the Ryzen AI 9 HX 370.

## [v0.2.5](https://github.com/jia1217/vigenflow/releases/tag/v0.2.5)

- **New:** [MiniMax-H3-Image](examples/minimax-h3-image.md), images of about 4 to 16 megapixels in six steps, and editing with one or two images. A 2048 × 2048 image takes about 60 s. `prepare_base.exe --only minimax_h3_image` converts the official files on your PC. The license grants no rights in the US, the EU, the UK or South Korea without a license from MiniMax.
- **New:** `weights_root` in `prepare/prepare_models.jsonc` now also sets the folder VigenFlow reads, for all models. `--weights-root` does the same for one run.
- **Improved:** longer prompts, up to each model's official limit. MOSS-Image-SFT no longer fails above 512 tokens.
- **Changed:** `prepare_base.exe` downloads nothing without `--only`.
- **Changed:** FLUX.2-klein-4B uses the official prompt template, so the same prompt and seed give a different image.
- **Fixed:** FLUX.3 image klein can edit pictures of about 440 × 440 pixels or less.

## [v0.2.4](https://github.com/jia1217/vigenflow/releases/tag/v0.2.4)

- **New:** Wan2.2 5B, text or image to video, up to 5 s at 24 fps. A 768 × 448, 2 s video takes about 34 s, including model loading. Opt-in download: `prepare_base.exe --only wan2_2_5B` (14.4 GB).
- **New:** Ming-Image 0.2 Design, for posters and other designs with text, with optional transparent backgrounds and one-image editing. It takes about 45 s to generate an image or 93 s to edit one, including model loading. Opt-in download: `prepare_base.exe --only ming_image_0_2` (22.5 GB).
- **Keep denoising weights loaded** now works with LTX-Video, Wan2.2 and Ming-Image.
- **Stop** now works for Wan2.2 and LTX-Video videos.

## [v0.2.3](https://github.com/jia1217/vigenflow/releases/tag/v0.2.3)

- **New:** Kandinsky ImageSR 2.0 in the **Upscaling** group. ×1 enhances, ×2 and ×4 upscale, keeping the aspect ratio, up to 4096 pixels per side. A 1024 × 1024 output takes about 5 s. Opt-in download: `prepare_base.exe --only kandinsky_image_sr` (5 GB).
- **New:** **Strength** 0–8 under **Advanced settings** for Kandinsky, and `scale` and `creativity` in the API.

## [v0.2.2](https://github.com/jia1217/vigenflow/releases/tag/v0.2.2)

- **[Ideogram 4.6 dev](examples/ideogram-4.6-dev.md)** generates from text and edits with 1–10 references. One 19 GiB download includes the FLUX.2 Klein VAE.
- **Live preview** shows intermediate frames during generation and editing. Use **Stop** to interrupt a run on supported systems.
- **Studio** lists FLUX.2 Klein 4B, FLUX.3 image klein, Qwen Image 2.1 Turbo and Ideogram once each. Add a reference to edit. Existing API clients can keep using the separate edit IDs. SeedVR2 has its own **Upscaling** group.

## [v0.2.1](https://github.com/jia1217/vigenflow/releases/tag/v0.2.1)

- **New:** MiniMax-H3, text or image to video with a generated soundtrack (5.17 to 14.38 s at 24 fps). A 5.17 s image-to-video at 576 × 768 takes about 5.5 minutes.
- **New:** `prepare_base.exe --only minimax_h3` converts MiniMax-H3's official weights on your PC (about 74 GB) after you accept its license. The license grants no rights in the US, the EU, the UK or South Korea without a license from MiniMax.
- **Changed:** packages for Windows and Ubuntu, and a v0.2.1 Docker image (installer option 10 for MiniMax-H3).

## [v0.2.0 Beta 9](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.9)

- **New:** image-to-video with LTX-Video 2B. Add a first frame and the video starts from it. The default video at 1216 × 704 takes about 74 s.
- **Improved:** with a first frame, the video size follows the image's shape (presets, **Match input** or a custom size).
- **Changed:** new LTX-Video weights (20.0 GB) with the VAE encoder. Beta 8 users run `prepare_base.exe --only ltx_video_2B` once.

## [v0.2.0 Beta 8](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.8) (2026-12-07)

- **New:** LTX-Video 2B, text-to-video. The default 4 s video at 1216 × 704 takes about 70 s.
- **Faster:** models stay loaded between images, so the next image starts sooner. A repeated prompt also skips the text encoder.
- **Faster:** new prompts load faster for FLUX.2-klein-4B, Krea 2 Turbo and Z-Image-Turbo. A new FLUX.2 prompt takes about 10 s instead of 18 s.

## [v0.2.0 Beta 7](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.7) (2026-12-01)

- **New:** MOSS-Image-SFT, a text-to-image model. It takes about 13 s with its default 4-step LoRA.
- **New:** LoRA styles for FLUX.3 image klein, for text-to-image and editing.
- **Faster:** most models take up to 8% less time at 1024 × 1024. FLUX.3 Edit takes about 12% less.
- **Fixed:** FLUX.1-schnell could sometimes make a different image from the same prompt, seed and settings. We only confirmed this bug in FLUX.1-schnell, but added the same protection to every model.

## [v0.2.0 Beta 6](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.6) (2026-11-23)

- **New:** FLUX.3 image klein, for text-to-image and for editing with up to 10 reference images.
- **New:** [ComfyUI nodes](https://github.com/jia1217/ComfyUI-vigenflow) for text-to-image, editing and upscaling, with workflow templates.
- **Improved:** **Generation details** shows the VAE encoder time for editing models.

## [v0.2.0 Beta 5](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.5) (2026-11-19)

- **New:** editing with several reference images: up to 4 for FLUX.2-klein-4B Edit and up to 10 for Qwen Image 2.1 Turbo Edit.
- **New:** SeedVR2-3B upscaler, for square images up to 2048 × 2048.
- **New:** Vigen Studio web UI, designed by [@olwaht](https://github.com/olwaht), with saved prompts, **@** image mentions, and light and dark themes.
- **Faster:** Qwen Image Edit is about 15% faster than in Beta 4. FLUX.2-klein-4B and Qwen Image are 6–8% faster.
- **Improved:** each model's memory is freed after every image.

## [v0.2.0 Beta 4](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.4) (2026-11-02)

- **New:** built-in web UI, with a before/after slider for editing.
- **New:** custom image sizes from 16 to 2048 pixels per side, in steps of 16, for all seven models.
- **New:** LoRA styles that download the first time you use them. You can also add your own.
- **Improved:** FLUX.2 and Qwen editing accept one reference image of any size.

## [v0.2.0 Beta 3](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.3) (2026-10-21)

- **New:** Qwen Image 2.1 Turbo, for text-to-image and editing. Both use the same weights.
- **New:** one-command install on Windows, and on Ubuntu 24.04 with Docker.
- **Improved:** OpenWebUI keeps images in your chats after VigenFlow restarts.
- **Faster:** on Windows, Krea 2 Turbo's final image-decoding step takes 1.85 s instead of 2.24 s.

## [v0.2.0 Beta 2](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.2) (2026-10-12)

- **New:** Krea 2 Turbo, a text-to-image model.
- **Changed:** weights are now saved in `all_model_weights` beside the package, so different versions can share them. The release notes explain how to move Beta 1 weights.
- **Fixed on Windows:** slow first FLUX.1-schnell images, leftover worker files, and a missing runtime file that could stop four model workers from starting.

## [v0.2.0 Beta 1](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.1) (2026-10-02)

- **New:** FLUX.1-schnell, a text-to-image model.
- **Changed:** all models use BFP16 weights, which are downloaded separately from the package.
- **Changed:** some model IDs have new names. See the release notes before updating scripts or OpenWebUI settings.
- **Improved:** image editing is available in the OpenWebUI model list, including follow-up edits.
- **Removed:** LoRA and GGUF models. LoRA styles returned in Beta 4.

## [v0.1.2](https://github.com/jia1217/vigenflow/releases/tag/v0.1.2) (2026-06-24)

- **Improved:** switch text-to-image and LoRA models in OpenWebUI without restarting `vgf-serve`.

## [v0.1.1](https://github.com/jia1217/vigenflow/releases/tag/v0.1.1) (2026-06-21)

- **New:** LoRA support for Z-Image-Turbo and FLUX.2-klein-4B.
- **New:** GGUF weight support.
- **New:** automatic model downloads and setup from Hugging Face.

## [v0.1.0](https://github.com/jia1217/vigenflow/releases/tag/v0.1.0) (2026-05-20)

- **First release:** Z-Image-Turbo and FLUX.2-klein-4B on AMD NPUs, for Windows and Linux.
