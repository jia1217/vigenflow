# Quick Install

[← Back to VigenFlow](../README.md)

The Docker installer pulls the latest published image. In **v0.2.4**, choose **13** for Ming-Image 0.2 Design or **14** for Wan2.2 5B. For the standalone ZIP, see the [v0.2.4 release instructions](https://github.com/jia1217/vigenflow/releases/tag/v0.2.4).

The quickest way to try VigenFlow: one command installs it, downloads the models you choose, and starts it with its built-in web UI. Press Enter at the model question for FLUX.2-klein-4B (8 GB), the fastest. Run the same command again to update VigenFlow or add models.

## 🪟 Windows

Install the [NPU driver](../README.md#-install-the-npu-driver-one-time) first. Then, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/jia1217/vigenflow/main/install.ps1 | iex
```

The installer checks the NPU driver, downloads the latest release, asks for an install folder and which models to download, then starts VigenFlow in its own window and opens its web UI. You can also choose to install OpenWebUI. It runs with [uv](https://github.com/astral-sh/uv), so you need neither Docker nor Python; its first start downloads about 2 GB and takes several minutes, then it opens in your browser. If Windows Firewall asks about `vgf-serve.exe`, either answer works for use on this PC. After a restart, start VigenFlow (and OpenWebUI, if you installed it) again from the Start menu, under VigenFlow.

## 🐧 Ubuntu (Docker or Podman)

```bash
curl -fsSL https://raw.githubusercontent.com/jia1217/vigenflow/main/docker/install.sh | bash
```

The installer checks for the NPU driver and offers to install it, installs Docker if you have neither Docker nor Podman, asks which models to download, and starts VigenFlow. When it finishes, open the address it prints, **<http://localhost:11283/>**: the built-in UI has the image size and LoRA styles. The Docker install no longer includes OpenWebUI. If you installed Beta 3 this way, run the same command to update; your weights are kept. The [Docker and Podman guide](docker.md) shows the same steps by hand, with Podman and Docker Compose.

To use the release packages instead, follow the [manual installation guide](installation.md).
