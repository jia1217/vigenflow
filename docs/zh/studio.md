# 使用 Studio

Studio 是 VigenFlow 运行时在浏览器中打开的网页界面。还没有安装的话，请先看[快速上手](get-started.md)。

Studio 的界面是英文，本页保留了按钮和选项的英文名称。

## 编辑图像

在 **Generation** 下选择模型，点击 **Add reference** 添加参考图，然后描述想要的修改。在提示词中输入 **@** 可以引用某张图像。拖动前后对比滑块可以查看效果。

## 生成透明背景图像

选择 `ming-image-0.2`，并让提示词以 `RGBA, 4-channel, transparent background` 开头。请看[贴纸示例](../examples/ming-image-0.2.md#transparent-background)。

## 放大图像

在 **Upscaling** 下选择 `seedvr2-3B` 或 `kandinsky-imagesr-2.0`，添加图像，然后点击 **Upscale image**。不需要提示词。

- **SeedVR2** 输出正方形图像，边长由你选择。
- **Kandinsky** 保持原图的宽高比。选择 **×1 Enhance**（增强）、**×2** 或 **×4**，并在 **Advanced settings** 中设置 **Strength**（强度）。

## 制作视频

在 **Video** 分组中选择 `ltx-video-2B`、`wan2.2-5B` 或 `minimax-h3`，描述视频内容，然后生成。结果是 MP4 文件，MiniMax-H3 的视频带有声音。

如果想从一张图像开始，把它添加到 **First frame (optional)**（首帧）。MiniMax-H3 还可以设置 **Last frame**（尾帧）。

## 使用 LoRA 风格

在浏览器中选择风格即可。Ideogram、MiniMax-H3-Image、Ming-Image、SeedVR2-3B 和 Kandinsky ImageSR 2.0 只使用基础权重。

要添加或删除风格，请编辑 `server_running/exe_models/<model>/loras.jsonc`，然后刷新页面。从 Civitai 下载大多需要 API 密钥，把它填在该文件的 `"civitai_token"` 字段中。

::: warning 注意
分享 `loras.jsonc` 之前，请先删除其中的 API 密钥。
:::

## 速度和内存

- **Keep denoising weights loaded**（保留去噪权重）默认开启，因此用相同的模型、尺寸和 LoRA 生成下一张图像时启动更快。对尺寸和时长相同的 LTX-Video 和 Wan2.2 视频也有效。它会在两次请求之间占用内存，例如 FLUX.2-klein-4B 约 8 GB，Wan2.2 约 7 GB，LTX-Video 约 3 GB。取消勾选后，每次请求结束都会释放内存。MiniMax-H3-Image 不支持这个选项，每生成一张图像都会重新读取权重。
- **Live preview**（实时预览）在支持的模型上默认开启。可以在 **Advanced settings** 中关闭，不影响最终图像。
- 如果开启了 **Keep denoising weights loaded**，点击 **Stop** 之后仍可继续使用已加载的权重。

## 提示词、保存图像和端口

- **重复使用提示词**：用 **Save as preset** 保存，之后在提示词框中输入 **/** 即可再次使用。
- **保存每张图像**：在启动命令中加上 `-k true`。图像保存在 `server_running/images`。
- **更改端口**：在 Windows 上加上 `--port 11286`，在 Ubuntu 上运行 `VGF_PORT=11290 ./start.sh`。
