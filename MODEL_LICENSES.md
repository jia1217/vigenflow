# Model Licenses

The VigenFlow source code is licensed under the [Apache License 2.0](LICENSE). **That license covers the code only, not model weights.** Each model and LoRA adapter stays under the license chosen by its original authors. This includes the BFP16 weights that the VigenFlow release packages contain.

Before you use a model, especially commercially, read its license on the upstream model card. The tables below were checked against Hugging Face on 2026-09-30, the Krea 2 Turbo row on 2026-10-12, the Qwen Image 2.1 Turbo license at upstream revision `fc13ba1986fcb905854dc8de2f52eee395f49b5b` on 2026-10-19, and the FLUX.3 image klein license at upstream revision `09561231f44e41381c461caf53d5452005a60ac9` on 2026-11-20. The `hammershoi`, `turbo4` and `dmd8` LoRA rows were checked on 2026-11-30, and the Ming-Image 0.2 Design and Wan2.2 TI2V-5B rows on 2026-12-24 at upstream revisions `0d203f806e99f4979d26ea3d19f60a7bd4f2292b` and `921dbaf3f1674a56f47e83fb80a34bac8a8f203e`.

## Base models

These weights are available through the preparation catalog; Qwen and SeedVR2 are opt-in. Native NPU+CPU conversion does not change the upstream license.

| Model | Upstream | License | Commercial use |
| --- | --- | --- | --- |
| FLUX.1-schnell | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | Apache-2.0 | Allowed |
| FLUX.2-klein-4B (text-to-image and editing) | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | Apache-2.0 | Allowed |
| FLUX.3 image klein (text-to-image and editing) | [black-forest-labs/flux-3-image-klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) | [FLUX Kommunity License v.1.0](model_licenses/flux3_image_klein/LICENSE) | Limited: the model itself may be used for non-commercial purposes only. Outputs may be used commercially only by a Qualifying User (you and your affiliates below USD 5 million gross annualized revenue). Other commercial use needs a license from Black Forest Labs. |
| Z-Image-Turbo | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | Apache-2.0 | Allowed |
| MOSS-Image-SFT (text-to-image; Beta 7 package) | [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT), with the [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) text encoder and the [FLUX.2-small-decoder](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder) | Apache-2.0 | Allowed |
| Krea 2 Turbo | [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) | [Krea 2 Community License](https://www.krea.ai/krea-2-licensing) | Limited: only while total company revenue, including affiliates, is below USD 1 million over the past twelve months. Above that, a separate Krea enterprise license is required. |
| SeedVR2-3B (image upscaling; opt-in weight preparation) | [ByteDance-Seed/SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) | Apache-2.0 | Allowed |
| Kandinsky ImageSR 2.0 (image enhancement and upscaling; opt-in weight preparation) | [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), with the FLUX.1-schnell VAE | MIT (VAE: Apache-2.0) | Allowed |
| Ming-Image 0.2 Design (generation and editing; opt-in weight preparation) | [inclusionAI/Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) | MIT | Allowed |
| Wan2.2 TI2V-5B (text and image to video; opt-in weight preparation), with a 4-step LoRA merged in | [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600](https://huggingface.co/Perflow-Shuai/Wan2.2-5B-NonAR-DMD-4Step-LoRA-r64-iter1600) | Apache-2.0 (model and LoRA) | Allowed |
| Qwen Image 2.1 Turbo (text-to-image and editing; opt-in weight preparation) | [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) | [Qwen RESEARCH LICENSE AGREEMENT](model_licenses/qwen_image_2_1_turbo/LICENSE) | Research/evaluation only under this agreement; commercial use requires a separate upstream license. |
| Ideogram 4.6 dev (generation and editing) | [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | [Ideogram Non-Commercial Model Agreement](model_licenses/ideogram_4_6_dev/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) | Limited. See section 2 for the US$1 million annual revenue threshold, affiliates and restrictions on commercial model services. |

The v0.2.2 Ideogram download includes the FLUX.2 Klein VAE encoder and decoder under Apache-2.0. The downloader asks for acceptance of the Ideogram agreement before downloading the weights. The agreement, the [Notice](model_licenses/ideogram_4_6_dev/Notice) with the list of modifications, and the [FLUX.2 VAE license](model_licenses/ideogram_4_6_dev/LICENSE-FLUX.2-VAE) are in `model_licenses/ideogram_4_6_dev/`.

See the upstream repositories for the text encoders and VAEs used by the other models.

LTX-Video 2B 0.9.8 distilled ([Lightricks/LTX-Video](https://huggingface.co/Lightricks/LTX-Video), Beta 8 package) is downloaded with `prepare_base.exe --only ltx_video_2B`. The denoiser, VAE and upscaler use the [LTXV Open Weights License 0.X](https://huggingface.co/Lightricks/LTX-Video/blob/8984fa25007f376c1a299016d0957a37a2f797bb/LTX-Video-Open-Weights-License-0.X.txt). Paragraph 4 and Attachment A apply to use and downstream distribution. Commercial use by entities with at least US$10 million in annual revenue requires a separate agreement with Lightricks. The T5-XXL text encoder and tokenizer ([google/t5-v1_1-xxl](https://huggingface.co/google/t5-v1_1-xxl)) use Apache-2.0. `prepare_base.exe` asks you to accept the terms, then unpacks `LICENSE`, `LICENSE-T5` and `Notice` into `all_model_weights/ltx_video_2B/`. Keep those files with any copy you make.

**MiniMax H3 (text or image to video with audio).** The base model and the LightX2V 4-step LoRA it runs with
are both under the [MiniMax H3 Community License Agreement](model_licenses/minimax_h3/LICENSE)
([upstream](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE), checked on 2026-12-12). The license grants rights only outside the Excluded Territories: the European Union,
the United Kingdom, the Republic of Korea and the United States of America. **If you are in one of them, apply to
MiniMax for a license before you use MiniMax H3: <https://platform.minimax.io/h3-license>.** Use must also follow
the Acceptable Use Policy (Exhibit A of the license). Commercial products must show "MiniMax H3" in their
interface, and companies with more than US$20 million in yearly revenue need MiniMax's written authorization.

VigenFlow does not distribute these weights. The v0.2.1 package's `prepare_base.exe --only minimax_h3` shows the terms, asks you to
type I agree, then downloads the official files and converts them on your computer into `all_model_weights/minimax_h3/`,
together with the LICENSE and a NOTICE file. Keep both with the folder. The same LICENSE and the
[NOTICE](model_licenses/minimax_h3/NOTICE) that the license requires are also in `model_licenses/minimax_h3/`. The sources are:

| Part | Source | License |
| --- | --- | --- |
| DiT (pruned, bf16), Qwen3-VL-32B text encoder, video and audio VAEs | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) | MiniMax H3 Community License (the text encoder builds on Qwen3-VL-32B, Apache-2.0) |
| LICENSE, tokenizer | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc) | MiniMax H3 Community License |
| 4-step distillation LoRA `minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16`, by LightX2V | [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo/tree/ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e) | MiniMax H3 Community License (the repo's LICENSE is identical to MiniMax's) |

**MiniMax-H3-Image (image generation and editing).** The model is under the
[MiniMax-H3-Image Community License Agreement](model_licenses/minimax_h3_image/LICENSE)
([upstream](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE), checked on 2026-12-28).
It is not the MiniMax H3 license. Its text and vision encoders come from the MiniMax H3 checkpoint, so the
[MiniMax H3 license](model_licenses/minimax_h3/LICENSE) above applies to them too. Both grant rights only outside the
European Union, the United Kingdom, the Republic of Korea and the United States of America, and the image license also
excludes using the images there. **If you are in one of them, get a license from MiniMax before you use this model:
<https://platform.minimax.io/console/license>.** You also need MiniMax's prior written authorization from the same page
if you and your affiliates have more than US$1 million in yearly revenue, or if you offer the model to others as a
hosted service. Commercial products must show "MiniMax-H3-Image" in their interface. The model and its images may not be
used to improve other AI models. Use must follow the Acceptable Use Policy (Exhibit A).

VigenFlow does not distribute these weights. `prepare_base.exe --only minimax_h3_image` shows the terms, asks you to
type I agree, then converts the official files on your computer into `all_model_weights/minimax_h3_image/`, together
with `LICENSE`, `LICENSE-MiniMax-H3` and `NOTICE`. Keep the three files with the folder. The license and the
[NOTICE](model_licenses/minimax_h3_image/NOTICE) are also in `model_licenses/minimax_h3_image/`. The sources are:

| Part | Source | License |
| --- | --- | --- |
| Transformer (pruned, bf16), image encoder and decoder | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/tree/bacff39403ac8e4a4cb6e34d5a130455b3da3bf2) | MiniMax-H3-Image Community License |
| LICENSE, tokenizer, VAE configuration | [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/tree/8ced60068623def5b74b4d10558117cb61d6482d) | MiniMax-H3-Image Community License |
| Qwen3-VL-32B text and vision encoders | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a35191437de05370da548e59aeabe2a5a09a) | MiniMax H3 Community License (builds on Qwen3-VL-32B, Apache-2.0) |

MOSS-Image-SFT weights are downloaded with the Beta 7 package's `prepare_base.exe --only moss_image_sft`. It unpacks `LICENSE`, `LICENSE-Qwen3.5-9B` (text encoder) and `Notice` into `all_model_weights/moss_image_sft/`. Keep those files with any copy you make.

SeedVR2-3B weights are downloaded with `prepare_base.exe --only seedvr2`, which saves the upstream `LICENSE` and a `Notice` with them. Keep those files with any copy you make.

Kandinsky ImageSR 2.0 weights are downloaded with `prepare_base.exe --only kandinsky_image_sr`, which saves the upstream MIT `LICENSE`, the VAE's Apache-2.0 `LICENSE-VAE` and a `Notice` with them in `all_model_weights/kandinsky_image_sr/`. Keep those files with any copy you make.

Ming-Image 0.2 Design and Wan2.2 TI2V-5B weights are downloaded with `prepare_base.exe --only ming_image_0_2` and `prepare_base.exe --only wan2_2_5B`. Both save the upstream license as `LICENSE`, with a conversion `Notice`, in the model folder. Keep those files with any copy you make.

Krea 2 Turbo is also subject to the [Krea Acceptable Use Policy](https://www.krea.ai/krea-2-use-policy). `prepare_base.exe` asks you to accept both before it downloads these weights, and it saves `LICENSE.pdf` and `Notice` with them. Keep those two files with any copy you make. The full license agreement controls; the row above is only a summary.

Qwen Image 2.1 Turbo's [upstream agreement](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/fc13ba1986fcb905854dc8de2f52eee395f49b5b/LICENSE)
defines non-commercial use as research or evaluation. Section 2 requires a separate commercial license
from `model-business@notice.qwencloud.com`. Redistribution remains subject to that grant and requires
the agreement, modification notices and attribution. The converted package includes the unchanged
`LICENSE` and an attribution/conversion [Notice](model_licenses/qwen_image_2_1_turbo/Notice), and
`prepare_base.exe` asks for acceptance before downloading its shards. Preserve these files with copies;
the VigenFlow code's Apache-2.0 license does not replace the weight license. The agreement also contains
naming and attribution conditions; consult its full text when publishing derived materials.

The [converted Qwen weight package](https://huggingface.co/Kelsey1217/Qwen-Image-2.1-Turbo-NPU-BFP16)
is publicly available through the opt-in preparation entry. Both tasks share one five-stage package.
Both Qwen workers are integrated into `vgf-serve` and the web UI; the source-code license does not
grant additional rights to the weights.

FLUX.3 image klein is under the [FLUX Kommunity License](model_licenses/flux3_image_klein/LICENSE). Non-commercial use excludes any use that earns revenue, runs in production, affects end users, or trains models for commercial use. Section 2.a lets a Qualifying User use the outputs commercially and run the model in production only to generate them. Section 2.e then requires content filtering or review of outputs before they are shared, and AI-generated disclosures where the law requires them. For any other commercial use see <https://bfl.ai/licensing>. Section 4 also forbids military, surveillance and biometric uses, among others. Redistribution must include the license, the attribution notice, a statement that the model was modified, and no claim that Black Forest Labs endorses it. The converted weights are such a modified version. The unchanged license, the [Notice](model_licenses/flux3_image_klein/Notice) and the Apache-2.0 [license](model_licenses/flux3_image_klein/LICENSE-Qwen3-VL-4B-Instruct) of the Qwen3-VL-4B-Instruct text encoder are in `model_licenses/flux3_image_klein/`. `prepare_base.exe` asks you to accept the license before it downloads the weights, and it unpacks the license files next to them in `all_model_weights/flux3_image_klein/`. Keep them with any copy you make. Both FLUX.3 workers (text-to-image and editing) use these weights.

Other models from the same families use different licenses. For example, [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) are under FLUX non-commercial licenses. If VigenFlow adds such a model, it will be listed here with its license. Its commercial use column will read "Not allowed".

## LoRA adapters

The LoRA catalogs (`src/server_unified/*_lora_models.jsonc`) list adapters that `vgf-serve` downloads from Hugging Face when you select them. These adapters are not included in the release packages.

| LoRA | Base model | Upstream | License |
| --- | --- | --- | --- |
| anime_style | FLUX.2-klein-4B | [Sawata97/flux2_4b_koni_animestyle](https://huggingface.co/Sawata97/flux2_4b_koni_animestyle) | Apache-2.0 |
| numzoo_style | FLUX.2-klein-4B | [goumsss/numzoo-flux2-klein-lora](https://huggingface.co/goumsss/numzoo-flux2-klein-lora) | Apache-2.0 |
| background_removal | FLUX.2-klein-4B edit | [fal/flux-2-klein-4B-background-remove-lora](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora) | Apache-2.0 |
| zoom_in | FLUX.2-klein-4B edit | [fal/flux-2-klein-4B-zoom-lora](https://huggingface.co/fal/flux-2-klein-4B-zoom-lora) | Apache-2.0 |
| 2x2 sprite sheet | FLUX.2-klein-4B edit | [fal/flux-2-klein-4b-spritesheet-lora](https://huggingface.co/fal/flux-2-klein-4b-spritesheet-lora) | Apache-2.0 |
| Danrisi_Lenovo_UltraReal | Z-Image-Turbo | [Danrisi/Lenovo_UltraReal_Z_Image](https://huggingface.co/Danrisi/Lenovo_UltraReal_Z_Image) | Apache-2.0 |
| JunkieMonkey69_ChaseInfinity | Z-Image-Turbo | [JunkieMonkey69/Chaseinfinity_ZimageTurbo](https://huggingface.co/JunkieMonkey69/Chaseinfinity_ZimageTurbo) | Apache-2.0 |
| Shakker-Labs-AWPortrait-Z | Z-Image-Turbo | [Shakker-Labs/AWPortrait-Z](https://huggingface.co/Shakker-Labs/AWPortrait-Z) | Apache-2.0 |
| jarod2212_PhysioShade detail Enhancer | Z-Image-Turbo | [jarod2212/PhysioShade_ZIT](https://huggingface.co/jarod2212/PhysioShade_ZIT) | Apache-2.0 |
| ostris_childrens-drawings | Z-Image-Turbo | [ostris/z_image_turbo_childrens_drawings](https://huggingface.co/ostris/z_image_turbo_childrens_drawings) | Apache-2.0 |
| renderartist_classic-painting-z | Z-Image-Turbo | [renderartist/Classic-Painting-Z-Image-Turbo-LoRA](https://huggingface.co/renderartist/Classic-Painting-Z-Image-Turbo-LoRA) | Apache-2.0 |
| renderartist_Technically-Color | Z-Image-Turbo | [renderartist/Technically-Color-Z-Image-Turbo](https://huggingface.co/renderartist/Technically-Color-Z-Image-Turbo) | Apache-2.0 |
| suayptalha-Realism | Z-Image-Turbo | [suayptalha/Z-Image-Turbo-Realism-LoRA](https://huggingface.co/suayptalha/Z-Image-Turbo-Realism-LoRA) | Apache-2.0 |
| tarn59_pixel_art_style | Z-Image-Turbo | [tarn59/pixel_art_style_lora_z_image_turbo](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo) | Apache-2.0 |
| wolfer45_nsfwv2-zit | Z-Image-Turbo | [wolfer45/nsfwv2-zit](https://huggingface.co/wolfer45/nsfwv2-zit) | None declared |

"None declared" means the model card states no license. Such an adapter grants no reuse rights beyond what its author gives you directly.

### LoRAs added in the Beta 7 package

The Beta 7 package lists these adapters in `server_running/exe_models/<worker>/loras.jsonc`. They are not included in the package; each one is downloaded the first time you use it. The base model's license also applies.

| LoRA | Base model | Upstream | License |
| --- | --- | --- | --- |
| turbo4 | MOSS-Image-SFT | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) | Apache-2.0 |
| dmd8 | MOSS-Image-SFT | [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) | Apache-2.0 |
| hammershoi | FLUX.3 image klein (text-to-image and editing) | [jejunepixels/Hammershoi-Flux3-LoRA](https://huggingface.co/jejunepixels/Hammershoi-Flux3-LoRA) | FLUX Kommunity License, the same license name as the base model. Non-commercial use; see the FLUX.3 terms above and the `LICENSE.md` and `NOTICE.md` on the source page. |

## Adding a model or LoRA

1. Read the license on the upstream model card and add a row above.
2. If the license restricts commercial use, redistribution, or modification, say so in the table and in the README's model list.
3. Only put converted weights in a release package if the license allows redistributing modified weights. Include the upstream license file with them.
