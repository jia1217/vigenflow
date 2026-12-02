# vgf-serve with the built-in web UI (Beta 7)

The source of the `vgf-serve` in the
[v0.2.0 Beta 7 release](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.7): the
OpenAI-compatible server plus the browser UI it serves at `/` (model picker, prompt, image size,
LoRA styles, editing with up to 10 reference images and a before/after slider, upscaling, PNG
download). The page is in `src/web_ui.hpp`; the LoRA lists the UI shows come from each worker's
`loras.jsonc` (`src/lora_list.cpp`). The model table is in `src/server_config.cpp`.

It serves 11 models: FLUX.1-schnell, FLUX.2-klein-4B and its editing model, FLUX.3 image klein and
its editing model, Krea 2 Turbo, MOSS-Image-SFT, Qwen Image 2.1 Turbo and its editing model,
Z-Image-Turbo, and the SeedVR2-3B upscaler. A model appears when its worker is in `exe_models/`.

- **MOSS-Image-SFT** takes its steps from the selected LoRAs (`steps` in its `loras.jsonc`): 4 with
  `turbo4`, 8 with `dmd8`, 50 without either. It ignores a request's `steps`, is never passed
  `--steps`, and rejects LoRAs with different step counts (HTTP 400). `GET /v1/models` adds
  `steps_from_loras`, `base_steps` and each LoRA's `steps`.
- **The editing models** get each uploaded reference as it is (`native_references`): FLUX.2-klein-4B
  Edit takes 1 to 4, FLUX.3 image klein Edit and Qwen Image 2.1 Turbo Edit 1 to 10. FLUX.3 resizes the
  references itself, as the official pipeline does (`reference_preparation: flux3`).
- **SeedVR2-3B** upscales to a square size and needs no prompt.

`../server_unified` is the earlier server source, used by the Beta 3 packaging scripts.

## Build (Ubuntu)

```bash
sudo apt install build-essential libboost-dev libboost-filesystem-dev libpng-dev nlohmann-json3-dev libstb-dev
bash build_ubuntu.sh            # -> vigenflow_ubuntu/vgf-serve
```

Stripped (`strip`), the result is the same file as `server_running/vgf-serve` in the Beta 7 Ubuntu
package.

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
# Server with fake one-shot workers: API, edits, chat, size/LoRA arguments, MOSS steps from its
# LoRAs, cleanup; --ui also drives the page in headless Chrome (needs google-chrome, node and node-ws).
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
