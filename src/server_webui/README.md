# vgf-serve with the built-in web UI (Beta 4)

The source of the `vgf-serve` in the
[v0.2.0 Beta 4 release](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.4): the
OpenAI-compatible server plus the browser UI it serves at `/` (model picker, prompt, image size,
LoRA styles, editing with a before/after slider, PNG download). The page is in `src/web_ui.hpp`;
the LoRA lists the UI shows come from each worker's `loras.jsonc` (`src/lora_list.cpp`).

`../server_unified` is the earlier server source, used by the Beta 3 packaging scripts.

## Build (Ubuntu)

```bash
sudo apt install build-essential libboost-dev libboost-filesystem-dev libpng-dev nlohmann-json3-dev libstb-dev
bash build_ubuntu.sh            # -> vigenflow_ubuntu/vgf-serve
```

Stripped (`strip`), the result is the same file as `server_running/vgf-serve` in the Beta 4 Ubuntu
package.

## Build (Windows)

With Visual Studio 2022 and vcpkg (`vcpkg install boost-filesystem libpng nlohmann-json --triplet
x64-windows`; `VCPKG_ROOT` defaults to `C:\dev\vcpkg`):

```bat
build_windows.bat               &rem -> vigenflow_win\vgf-serve.exe, libpng16.dll, zlib1.dll
```

Copy the three files into an extracted Windows package's `server_running\`. Its workers are the
launchers in `src/exe_models_win` with `src/lib` as `server_running\lib` (see `docs/README_src.md`).
MSVC allows at most 16380 bytes in one string literal, so `src/web_ui.hpp` keeps the page as adjacent
raw strings; keep each piece below that size when editing it.

## MOSS-Image-SFT

`moss-image-sft` uses 50 steps (CFG 3) without a LoRA. Its distilled LoRAs set their own step count
with `"steps"` in the worker's `loras.jsonc` (turbo4: 4, dmd8: 8). A request that selects such a LoRA
and gives no `steps` uses that count, and the browser UI switches the steps when one is picked.
Two such LoRAs in one request are refused. `--steps` on the command line overrides them. Each side
must be at least 256 pixels.

## FLUX.3 Klein and SeedVR2

- `flux3-image-klein` (text to image) and `flux3-image-klein-edit` use 16 steps, and each side must be
  at least 64 pixels. The edit model takes 1 to 10 reference images (PNG or JPEG) per request. The
  server passes them to the worker unchanged, because the worker prepares them itself, and always
  passes the output size. The other edit models use only the first image.
- `seedvr2-3B` is an upscaler, called through `POST /v1/images/edits` with one image and no prompt. The
  output is square (`size` like `2048x2048`) and is passed as `--upscaling_size`. The server crops the
  picture to multiples of 16 and the worker resizes it.

The Ubuntu SeedVR2 worker is `src/exe_models/seedvr2_3B`. The Windows workers for all three are in
the Windows release package (`exe_models/flux3_image_klein`, `flux3_image_klein_edit`, `seedvr2_3B`),
not in `src/exe_models_win`. Without a worker, a model is left out of `/v1/models`.

## Run

`vgf-serve` finds the workers in `exe_models/<model>/` next to itself, the NPU files in
`../all_npu_files/` and the weights in `../../all_model_weights/`, as in the release package. To try
a build, copy it into an extracted package's `server_running/` folder and start it there:

```bash
./vgf-serve --model flux1-schnell   # then open http://127.0.0.1:11283/
```

`./vgf-serve --help` lists the options (port, default model, seed, steps, keeping images).

## Tests (no NPU or weights needed)

```bash
# Server with fake one-shot workers: API, edits, chat, size/LoRA arguments, cleanup;
# --ui also drives the page in headless Chrome (needs google-chrome, node and node-ws).
python3 tests/test_balanced_only.py --ui

# Edit sizes, cropping and request parsing on the CPU.
g++ -std=c++17 -O2 -Isrc tests/edit_sizes_test.cpp src/input_image.cpp src/request_parser.cpp \
  src/server_config.cpp src/lora_list.cpp src/file_utils.cpp -lpng -o /tmp/edit_sizes_test
/tmp/edit_sizes_test

# The page's editing view with stand-in images, against a running server (no worker is started).
node tests/ui_comparison_test.js http://127.0.0.1:11283/ /tmp/vgf-ui-comparison
```

`tests/ui_click_test.js` (`node tests/ui_click_test.js <url> <chrome profile dir> <screenshot.png>`)
clicks through a custom size and the LoRA boxes, then runs one real generation, so it needs a
server with the NPU and model weights.
