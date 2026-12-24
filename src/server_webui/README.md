# vgf-serve with the built-in web UI (Beta 9)

The browser UI at `/` supports image generation, LoRA styles, editing with up to 10 reference
images, before/after comparisons, upscaling, text-to-video and image-to-video generation. It previews generated
images and videos and offers them for download as PNG or MP4. The page is in `src/web_ui.hpp`.
Its model list comes from `src/server_config.cpp` and the available LoRAs from each worker's
`loras.jsonc`.

The server recognizes 19 models across the FLUX, Ideogram, Kandinsky, Krea, Ming, MOSS, Qwen, Z-Image,
SeedVR2, LTX, MiniMax and Wan families. Each model appears when its worker is installed in `exe_models/`.

- **LTX-Video 2B** generates an MP4 from a prompt. Select the model, size, duration and frame rate
  in the UI, or send a JSON request to `POST /v1/videos/generations`. For example,
  `{"model":"ltx-video-2B","prompt":"A fox in the snow","size":"768x512","num_frames":49,"frame_rate":24,"response_format":"url"}`
  returns a video URL. Each side must be 256–1280 pixels in multiples of 32. Supply either
  `num_frames` (9–121, frames are 8k + 1) or `seconds`, which rounds to the nearest supported
  frame count. When the installed worker accepts a first frame, the page offers an optional image
  and the request may include `"image"` (base64 or a data URL). The worker receives it as `--image`.
- **MiniMax-H3** is the same video request. It runs at 24 fps only. Frames are 17k + 5, from 124 to
  345, and a length rounds up to the next valid count. Each side is 256–1024 pixels in multiples of
  32, with an aspect ratio from 1:4 to 4:1. A longer clip may need a smaller size. With a first
  frame and no size, the server chooses the canvas from the image. The page has optional Sound and
  Music boxes; when either is filled it sends the prompt as
  `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`. The server
  forwards that prompt as written.
- **Wan2.2 5B** (`wan2.2-5B`) is the same video request at 24 fps. Frames are 4k + 1, from 5 to 121, and
  each side is 448–1280 pixels in multiples of 32. The page offers an optional first frame, which the
  worker crops around its center to the video's shape. Sizes above 1280 × 704 pixels in area allow fewer than 121 frames
  (1152 × 800: 117). Without a length the server makes the longest video that fits, up to 121 frames; the web
  page puts the longest length for the size in the box.
- **One model for generating and editing.** When both workers of a pair are installed (FLUX.2
  klein 4B, Qwen Image 2.1 Turbo, FLUX.3 image klein, Ideogram 4.6 dev, Ming-Image 0.2), the page lists one model:
  with no reference images it generates, and with references it edits. `GET /v1/models` gives the
  generation entry `"edit_model"` and the edit entry `"merged_into"`. The API accepts either id
  for both endpoints and runs the worker that fits the request.
- **Keep denoising weights loaded** is enabled by default for workers that advertise
  `keep_denoising` in `GET /v1/models`. Compatible requests reuse the running worker. Turning the
  option off (or sending `"keep_denoising": false`) releases it on the next generation. A change
  to the model, size or LoRA selection can also require a new worker. For LTX-Video and Wan2.2 so does a
  change of length or frame rate; a start image does not. When memory is short, these two release the
  weights before decoding and read them again for the next video.
- **Live preview** shows a rough image after each denoising step for models that advertise
  `supports_preview` in `GET /v1/models`: any image worker whose binary has the `--preview_interval`
  option (Ideogram 4.6 dev, FLUX.1 schnell, FLUX.2 klein 4B, FLUX.3 image klein, Krea 2 Turbo,
  Qwen Image 2.1 Turbo, Z-Image Turbo, MOSS Image and Ming-Image 0.2, and the FLUX.2, FLUX.3 and Qwen edit
  workers). It is on by default in the page's Advanced settings. Each frame maps the latent straight to RGB without the VAE decoder:
  about 9 ms a frame at 1024 × 1024, which is not counted as denoising time.
  API clients send `"stream": true` to `POST /v1/images/generations` or `/v1/images/edits`. The
  reply is then server-sent events in OpenAI's image streaming format:
  - an `image_generation.partial_image` event (`image_edit.partial_image` for edits) for each
    frame, with a JPEG `b64_json`, `partial_image_index`, `step` and `steps`;
  - one `image_generation.completed` (`image_edit.completed`) event with the final image as
    `b64_json`, or as `url` with `"response_format": "url"`, and the `metadata`;
  - an `error` event instead, if the request fails after the stream has started.

  Ask for frames with `"preview": {"interval": 1, "size": 256}` (`true` uses these defaults; `size`
  is the longest side, 64–1024 pixels) or OpenAI's `"partial_images": N` (at most N frames, spread
  over the steps). Multipart edits send `preview` as JSON text. Frames without `"stream": true`
  are refused. A model without previews sends only the completed event.

  ```bash
  curl -N http://127.0.0.1:11283/v1/images/generations -H 'Content-Type: application/json' \
    -d '{"model":"ideogram-4.6-dev","prompt":"A lighthouse in a storm","stream":true,"preview":true}'
  ```
- **Stop** appears next to the progress badge while a model that advertises `supports_cancel` in
  `GET /v1/models` is working: any image or video worker whose binary handles the stop request
  (every image model above, LTX-Video and Wan2.2, and on Windows also MiniMax H3). It sends `POST /v1/cancel`, which
  answers `{"stopping": true}`, or 409 when nothing is running or the running model cannot stop.
  The worker stops after its current step, usually within a second or two, and a kept worker keeps
  its weights loaded (a kept Qwen edit worker finishes the image and discards it, about ten
  seconds more). The stopped request then fails with 409 and `"cancelled": true`; a stream ends
  with an `error` event whose `code` is `cancelled`. A request finished before the stop is
  delivered as usual.

- **MOSS-Image-SFT** uses a selected LoRA's steps unless the request gives `steps`; see
  [MOSS-Image-SFT](#moss-image-sft).
- **The editing models** get each uploaded reference as it is (`native_references`): FLUX.2-klein-4B
  Edit takes 1 to 4, FLUX.3 image klein Edit and Qwen Image 2.1 Turbo Edit 1 to 10. FLUX.3 resizes the
  references itself, as the official pipeline does (`reference_preparation: flux3`).
- **Ming-Image 0.2 Design** (`ming-image-0.2`, editing `ming-image-0.2-edit`) always runs 12 steps and writes a PNG
  with transparency. It edits one image at up to 1.1 megapixels (`size_limits.max_pixels` in `GET /v1/models`).
  For a transparent background, start the prompt with `RGBA, 4-channel, transparent background`.
- **SeedVR2-3B** upscales to a square size and needs no prompt.
- **Kandinsky ImageSR 2.0** (`kandinsky-imagesr-2.0`) enhances (x1) or upscales (x2, x4) the original upload
  without a prompt and keeps its aspect ratio. The page shows x1/x2/x4 buttons (default x2) and a Strength
  slider (0..8, default 4) under Advanced settings. The API takes `scale` (1, 2 or 4) and `creativity`
  (0..8); outputs are limited to 4096 pixels per side. A square `size` still works instead of `scale`.
- **Ideogram 4.6 dev** provides `ideogram-4.6-dev` for generation and
  `ideogram-4.6-dev-edit` for edits. Both use the optional Ubuntu worker
  `exe_models/ideogram_4_6_dev/run.exe`. See the [runtime setup](../models/ideogram_4_6_dev/README.md).
  For a development build, select the model with `--model` and pass
  `--exe-path /path/to/ideo_npu_test/run.exe`. For these models
  `-w` overrides the text weights and `-n` the DiT bundle. The default is 12
  steps. Send 1–10 ordered images to `/v1/images/edits`. References use a
  32 × 32 grid and share 20,480 tokens. The WebUI Auto setting reduces
  large inputs to fit. Each aligned input and the requested output must have
  256–2048 pixels per side and an aspect ratio up to 6:1. Output dimensions
  use increments of 16. The worker supports base weights only.

`../server_unified` is the earlier server source, used by the Beta 3 packaging scripts.

## Build (Ubuntu)

```bash
sudo apt install build-essential libboost-dev libboost-filesystem-dev libpng-dev nlohmann-json3-dev libstb-dev
bash build_ubuntu.sh            # -> vigenflow_ubuntu/vgf-serve
```

The Beta 7 Ubuntu package's `vgf-serve` was built from this source before the MOSS step rules below
were added. In that build, MOSS always takes its steps from the selected LoRAs and is never passed
`--steps`, and each side can be as small as 16 pixels.

## Build (Windows)

With Visual Studio 2022 and vcpkg (`vcpkg install boost-filesystem libpng nlohmann-json --triplet
x64-windows`; `VCPKG_ROOT` defaults to `C:\dev\vcpkg`):

```bat
build_windows.bat               &rem -> vigenflow_win\vgf-serve.exe, libpng16.dll, zlib1.dll
```

Copy the three files into an extracted Windows package's `server_running\`. Its workers are the
launchers in `src/exe_models_win` with `src/lib` as `server_running\lib` (see `docs/README_src.md`).
In the beta9 Windows package, launch `start_windows.bat`, open the printed address and select
`ltx-video-2B`. Add a PNG or JPEG under **First frame (optional)** for image-to-video, or leave it
empty for text-to-video. Enter a prompt and select **Generate** to preview or download the MP4.
Image-to-video uses the T2V/I2V weights and beta9's FFmpeg. The server detects the first-frame
option in both the standalone worker and the DLL-backed launcher.

MSVC allows at most 16380 bytes in one string literal, so `src/web_ui.hpp` keeps the page as adjacent
raw strings; keep each piece below that size when editing it.

## MOSS-Image-SFT

`moss-image-sft` uses 50 steps (CFG 3) without a LoRA. Its distilled LoRAs set their own step count
with `"steps"` in the worker's `loras.jsonc` (turbo4: 4, dmd8: 8). A request that selects such a LoRA
and gives no `steps` uses that count, and the browser UI switches the steps when one is picked.
Two such LoRAs in one request are refused. `--steps` on the command line overrides them. Each side
must be at least 256 pixels.

## Run

`vgf-serve` finds the workers in `exe_models/<model>/` next to itself, the NPU files in
`../all_npu_files/` and the weights in `../../all_model_weights/`, as in the release package. To try
a build, copy it into an extracted package's `server_running/` folder and start it there. A request for a
model whose weights folder is missing fails with the `prepare_base.exe` command that installs it.

```bash
./vgf-serve --model flux1-schnell   # then open http://127.0.0.1:11283/
```

`./vgf-serve --help` lists the options (port, default model, seed, steps, keeping images).

## Tests (no NPU or weights needed)

```bash
# Exercise the image, edit, chat and video APIs with one-shot and persistent test workers.
# --ui checks the page in headless Chrome and requires google-chrome, node, node-ws and ffmpeg.
python3 tests/test_balanced_only.py --ui

# Edit and upscale sizes, cropping and request parsing on the CPU.
g++ -std=c++17 -O2 -Isrc tests/edit_sizes_test.cpp src/input_image.cpp src/request_parser.cpp \
  src/server_config.cpp src/lora_list.cpp src/file_utils.cpp -lpng -o /tmp/edit_sizes_test
/tmp/edit_sizes_test

# The page's editing view with stand-in images, against a running server (no worker is started).
node tests/ui_comparison_test.js http://127.0.0.1:11283/ /tmp/vgf-ui-comparison
```

`tests/ui_click_test.js` (`node tests/ui_click_test.js <url> <chrome profile dir> <screenshot.png>`)
clicks through a custom size and the LoRA boxes, then runs one real generation, so it needs a
server with the NPU and model weights.
