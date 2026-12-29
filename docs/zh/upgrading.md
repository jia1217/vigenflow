# 升级

以下步骤适用于 ZIP 软件包。如果你使用 Docker 或一键安装，再次运行同一条安装命令即可，请看 [Docker：更新](docker.md#从-v023-更新)。

## 升级到 v0.2.5

1. 停止旧版本的服务器。
2. 把 v0.2.5 解压到单独的文件夹，并与 `all_model_weights` 文件夹放在一起，这样可以继续使用已下载的权重。不要把新文件复制到旧的 VigenFlow 文件夹中。如果权重放在其他位置，请在新文件夹中[设置 `weights_root`](get-started.md#把权重放在其他文件夹)。
3. 如果你添加过自己的 LoRA，把这些条目复制到 v0.2.5 中同一模型的 `loras.jsonc` 文件。

**下载程序现在需要指定模型名称。** 不加 `--only` 时不会下载任何模型。要更新已有的权重，请写出它们的名称：

::: code-group

```powershell [Windows (PowerShell)]
.\prepare\prepare_base.exe --only flux2_klein_4B,z_image_turbo
```

```bash [Ubuntu]
prepare/prepare_base.exe --only flux2_klein_4B,z_image_turbo
```

:::

**生成的图像可能会改变。** FLUX.2-klein-4B 现在使用官方提示词模板，因此相同的提示词和种子会生成与 v0.2.4 不同的图像。FLUX.3 的图像可能有细微差别。

**要添加 MiniMax-H3-Image**，请先阅读[它的页面（英文）](../examples/minimax-h3-image.md#download)：它的许可证不适用于部分国家和地区，并且模型需要在你的电脑上转换。

## 升级到 v0.2.4

1. 停止 v0.2.3 服务器。
2. 把 v0.2.4 解压到单独的文件夹，并与 `all_model_weights` 文件夹放在一起，这样可以继续使用已下载的权重。不要把新文件复制到旧的 VigenFlow 文件夹中。
3. 要添加新模型，请在 v0.2.4 文件夹中运行下载程序。如果要下载 Ming-Image，把 `wan2_2_5B` 换成 `ming_image_0_2`：

   ::: code-group

   ```powershell [Windows (PowerShell)]
   .\prepare\prepare_base.exe --only wan2_2_5B
   ```

   ```bash [Ubuntu]
   prepare/prepare_base.exe --only wan2_2_5B
   ```

   :::

4. 如果你添加过自己的 LoRA，把这些条目复制到 v0.2.4 中同一模型的 `loras.jsonc` 文件。

**从 v0.2.2 或更早版本升级**：要添加 Kandinsky ImageSR 2.0，还需要用 `--only kandinsky_image_sr` 运行下载程序。

**从 v0.2.1 或更早版本升级**：要添加 Ideogram 4.6 dev，还需要用 `--only ideogram_4_6_dev` 运行下载程序，然后阅读[许可证](models.md#模型许可证)，接受的话输入 `I agree`。

## 从 Beta 8 或更早版本升级

1. 停止 Beta 8 服务器。
2. 把新版本解压到 `all_model_weights` 文件夹旁边。图像模型会继续使用已有的权重。
3. 如果你使用 LTX-Video，用新版本的下载程序运行一次 `--only ltx_video_2B`。它会把 Beta 8 的 LTX-Video 权重换成图生视频所需的新权重（20.0 GB）。
4. 如果你添加过自己的 LoRA，把这些条目复制到新版本中同一模型的 `loras.jsonc` 文件。

**从 Beta 7 或更早版本升级**：FLUX.2、Krea 2 和 Z-Image 的文本编码器文件，请另看 [Beta 8 发布说明](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.8)。

每个版本的改动见[更新日志（英文）](../updated_logs.md)。
