---
layout: home
title: VigenFlow docs
titleTemplate: false
hero:
  name: VigenFlow
  text: "Images and videos <br>on your AMD Ryzen AI NPU"
  tagline: Create, edit and upscale images, and make short videos, in your browser. Your files stay on your PC.
  actions:
    - theme: brand
      text: Get started
      link: /get-started
    - theme: alt
      text: Choose a model
      link: /models
    - theme: alt
      text: Fix a problem
      link: /troubleshooting
downloads:
  - text: Download for Windows (v0.2.5)
    link: https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip
  - text: Download for Ubuntu (v0.2.5)
    link: https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip
features:
  - title: Create images
    details: Ten text-to-image models. FLUX.2-klein-4B makes a 1024 × 1024 image in 7.7 s.
    link: /models#text-to-image
    linkText: Text-to-image models
  - title: Edit and upscale
    details: Change a photo with a prompt, combine several reference images, or upscale up to ×4.
    link: /models#editing-and-upscaling
    linkText: Editing models
  - title: Make videos
    details: Start from a prompt or a first frame. MiniMax-H3 also adds sound.
    link: /models#video
    linkText: Video models
  - title: Build on the source
    details: Read the full design of three models, down to the code on each NPU core, or add your own.
    link: /develop
    linkText: Build on VigenFlow
---

<p class="home-note">Time for one image on a Ryzen AI 9 HX 370 with Ubuntu, after the model has loaded. The pictures are real results and denoising steps from FLUX.2-klein-4B, with shortened prompts, shown at about the speed of that PC. See the <a href="./gallery.md">gallery</a> for more.</p>
