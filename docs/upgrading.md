# Upgrade

These steps are for the ZIP packages. With Docker or Quick install, run the same install command again; see [Docker: updating](docker.md#updating-from-v024).

## To v0.2.5

1. Stop the old server.
2. Extract v0.2.5 into its own folder, beside your `all_model_weights` folder, to reuse your existing downloads. Don't copy its files into an older VigenFlow folder. If you keep the weights somewhere else, [set `weights_root`](get-started.md#keep-the-weights-in-another-folder) in the new folder.
3. If you added your own LoRAs, copy those entries into the same model's `loras.jsonc` file in v0.2.5.

**The downloader now needs a model name.** Without `--only`, it downloads nothing. To update the weights you have, name them:

::: code-group

```powershell [Windows (PowerShell)]
.\prepare\prepare_base.exe --only flux2_klein_4B,z_image_turbo
```

```bash [Ubuntu]
prepare/prepare_base.exe --only flux2_klein_4B,z_image_turbo
```

:::

**Your images can change.** FLUX.2-klein-4B now uses the model's official prompt template, so the same prompt and seed give a different image than in v0.2.4. FLUX.3 images can differ slightly.

**To add MiniMax-H3-Image,** read [its page](examples/minimax-h3-image.md#download) first: its license excludes some countries, and the model is converted on your PC.

## To v0.2.4

1. Stop the v0.2.3 server.
2. Extract v0.2.4 into its own folder, beside your `all_model_weights` folder, to reuse your existing downloads. Don't copy its files into an older VigenFlow folder.
3. To add a new model, run the downloader from the v0.2.4 folder. For Ming-Image, use `ming_image_0_2` instead of `wan2_2_5B`:

   ::: code-group

   ```powershell [Windows (PowerShell)]
   .\prepare\prepare_base.exe --only wan2_2_5B
   ```

   ```bash [Ubuntu]
   prepare/prepare_base.exe --only wan2_2_5B
   ```

   :::

4. If you added your own LoRAs, copy those entries into the same model's `loras.jsonc` file in v0.2.4.

**From v0.2.2 or older:** to add Kandinsky ImageSR 2.0, also run the downloader with `--only kandinsky_image_sr`.

**From v0.2.1 or older:** to add Ideogram 4.6 dev, also run it with `--only ideogram_4_6_dev`, then review the [license](models.md#model-licenses) and type `I agree` if you accept it.

## From Beta 8 or older

1. Stop the Beta 8 server.
2. Extract the new version beside your `all_model_weights` folder. The image models keep using the weights you already have.
3. If you use LTX-Video, run the new version's downloader once with `--only ltx_video_2B`. It replaces the Beta 8 LTX-Video weights with the new ones (20.0 GB) that image-to-video needs.
4. If you added your own LoRAs, copy those entries into the same model's `loras.jsonc` file in the new version.

**From Beta 7 or older:** also see the [Beta 8 release notes](https://github.com/jia1217/vigenflow/releases/tag/v0.2.0-beta.8) for the text-encoder files of FLUX.2, Krea 2 and Z-Image.

See the [update logs](updated_logs.md) for the changes in every version.
