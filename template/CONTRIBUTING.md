# Contributing

| To change | Look in | Then run |
|---|---|---|
| A model stage | `models/<model>/src/` and `include/` | `make worker MODEL=<model>` and compare images |
| The VAE decoder, options, LoRA or worker requests | `models/common/` | `make worker` for every model and compare images |
| An NPU program | [npu_designs/](npu_designs/README.md) | `make designs MODEL=<model> DESIGN=<name>` and compare images |
| Weight downloads | `tools/weights/` | `make test-weights` |
| Server or web page | `tools/server/` | `make server` and `python3 tools/server/tests/test_balanced_only.py` |

`make test` runs the CPU tests. They need GCC 13, GNU Make, Python 3.10+, curl and nlohmann-json, but
no NPU. The server test also needs Boost, libpng, stb and Pillow.

**Compare images.** Make the same prompt, seed and size before and after your change, and compare the
files. Include one image that is not square. A refactor of the C++ code should give identical files.
Note that `-ffast-math` lets the compiler reorder CPU math, so even moving a calculation can change
the last bits. If a model shares the file you changed, check that model too.

In your pull request, say what you tested on the CPU and what you tested on the NPU.
