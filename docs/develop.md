# Build on VigenFlow

VigenFlow's [template](../template/README.md) is the full source of three models. Use it to learn how a model runs on the NPU, change a design, or add your own diffusion transformer (DiT).

| Model | What it does | Guide to each module |
| --- | --- | --- |
| FLUX.1-schnell | Text to image | [FLUX.1](../template/docs/flux1_schnell.md) |
| FLUX.2-klein-4B | Text to image, and editing with 1–4 reference images | [FLUX.2](../template/docs/flux2_klein_4B.md) |
| Z-Image-Turbo | Text to image | [Z-Image](../template/docs/z_image_turbo.md) |

The template runs on Ubuntu 24.04. The other VigenFlow models come as ready-to-run programs.

## What's in the source

| Part | What it does |
| --- | --- |
| [Models](../template/models) | C++ pipelines: text encoder, denoiser and VAE |
| [Runtime](../template/runtime) | Creates buffers, starts NPU programs and writes instructions for new image sizes |
| [NPU designs](../template/npu_designs/README.md) | Python arrays that place the cores and move the data, and the C++ kernel that runs on each core |
| [Tools](../template/tools) | Weight downloader, web server and tests |

You can rebuild the NPU programs with AMD's open-source Peano compiler. You don't need a Vitis license.

## Make your first image from source

You need Ubuntu 24.04, an XDNA 2 NPU, and XRT with its development headers. Follow the [quick start](../template/README.md#quick-start). It installs the build tools, builds the program, downloads the weights and gets the NPU programs.

If you only want to make images, [install the package](get-started.md) instead. It has more models and nothing to build.

## Add your own model

Many image and video models are made of the same parts: matrix products, attention and a VAE. The template has NPU designs for them, so you may not need any new NPU code.

[Add your own model](../template/docs/add_a_model.md) covers each step, with Z-Image-Turbo as the example:

1. Check that the model fits.
2. Copy the closest model.
3. Choose the matrix shapes and build the NPU programs.
4. Convert the weights.
5. Write the stages, and compare each one with the original model.

## Read the paper

[VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs](https://arxiv.org/abs/2612.45582) explains the designs and their speed. [Differences from the paper](../template/docs/paper.md) links each design in the paper to its source and lists what the code does differently.

If you use VigenFlow in research, please [cite the paper](https://github.com/jia1217/vigenflow#-citation-and-acknowledgement).

## Contribute

Port a model, speed up a kernel, test another Ryzen AI processor or improve the guides. [Contributing](../template/CONTRIBUTING.md) says what to run before you open a pull request. Ask questions on [Discord](https://discord.gg/87DnMjsccu).
