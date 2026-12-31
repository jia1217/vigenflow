---
layout: home
title: VigenFlow 文档
titleTemplate: false
hero:
  name: VigenFlow
  text: "在 AMD Ryzen AI NPU 上<br>生成图像和视频"
  tagline: 在浏览器里生成、编辑和放大图像，制作短视频。<br>文件始终留在你的电脑上。
  actions:
    - theme: brand
      text: 快速上手
      link: /zh/get-started
    - theme: alt
      text: 选择模型
      link: /zh/models
    - theme: alt
      text: 解决问题
      link: /zh/troubleshooting
downloads:
  - text: 下载 Windows 版（v0.2.5）
    link: https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_windows_amd64.zip
  - text: 下载 Ubuntu 版（v0.2.5）
    link: https://github.com/jia1217/vigenflow/releases/download/v0.2.5/vgf_0.2.5_ubuntu_amd64.zip
features:
  - title: 生成图像
    details: 十个文生图模型。FLUX.2-klein-4B 生成一张 1024 × 1024 图像只需 7.7 秒。
    link: /zh/models#文生图
    linkText: 文生图模型
  - title: 编辑和放大
    details: 用提示词修改照片，组合多张参考图，或把图像放大到最高 ×4。
    link: /zh/models#编辑和放大
    linkText: 编辑模型
  - title: 制作视频
    details: 从提示词或首帧开始。MiniMax-H3 还能生成声音。
    link: /zh/models#视频
    linkText: 视频模型
  - title: 基于源代码开发
    details: 查看三个模型的完整设计，包括每个 NPU 核心上的代码，或加入自己的模型。
    link: /zh/develop
    linkText: 基于 VigenFlow 开发
---

<p class="home-note">用时是在 Ryzen AI 9 HX 370 和 Ubuntu 上生成一张图像的时间，不含模型加载。图中画面是 FLUX.2-klein-4B 的真实结果和去噪步骤，播放速度与这台电脑的实际速度相近，显示的提示词有删减。更多图像见<a href="./gallery.md">示例图库</a>。</p>
