# VigenFlow quick install for Windows. In PowerShell:
#
#   irm https://raw.githubusercontent.com/jia1217/vigenflow/main/install.ps1 | iex
#
# Checks the NPU driver, downloads the latest Windows release, asks which models to download, starts
# vgf-serve.exe in its own window and opens its web UI. OpenWebUI is optional (run with uv, so neither
# Docker nor Python has to be installed). Run it again to update VigenFlow, update the weights or add
# models; downloaded weights are kept. The install folder holds what installing a release zip by hand gives:
#   vgf_<version>_windows_amd64\         the release package (Beta 4: vgf-<version>-windows\,
#                                        earlier: vigenflow_<version>_windows_amd64\)
#   all_model_weights\                   the weights, shared by every version
#   openwebui\                           OpenWebUI, its Python and its data (optional)
#   Start VigenFlow.cmd, Start OpenWebUI.cmd, also in the Start menu under VigenFlow
#
# Unattended runs: set these first, for example $env:VIGENFLOW_MODELS = 'flux2_klein_4B'
#   VIGENFLOW_DIR                  install folder (default: the one used last, else %USERPROFILE%\VigenFlow)
#   VIGENFLOW_MODELS               models to download, comma-separated, or all (default: ask)
#   VIGENFLOW_ACCEPT_KREA_LICENSE  yes accepts Krea 2 Turbo's license (krea2_turbo)
#   VIGENFLOW_ACCEPT_QWEN_LICENSE  yes accepts Qwen's license (qwen_image_2_1_turbo)
#   VIGENFLOW_ACCEPT_FLUX3_LICENSE yes accepts the FLUX Kommunity License (flux3_image_klein)
#   VIGENFLOW_ACCEPT_LTX_LICENSE   yes accepts the LTXV Open Weights License (ltx_video_2B)
#   VIGENFLOW_ACCEPT_MINIMAX_H3_LICENSE  yes accepts the MiniMax H3 Community License (minimax_h3)
#   VIGENFLOW_ACCEPT_IDEOGRAM_LICENSE    yes accepts the Ideogram Non-Commercial Model Agreement (ideogram_4_6_dev)
#   VIGENFLOW_WEBUI                1 or 0: also start OpenWebUI or not (default: ask; VigenFlow has its own web UI)
#
# Written for Windows PowerShell 5.1, which irm | iex runs in by default.

function Install-VigenFlow {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # Windows PowerShell downloads many times slower with a progress bar

    $repo = 'jia1217/vigenflow'
    $apiPort = 11283
    $webuiVersion = '0.11.4'  # the OpenWebUI version VigenFlow is tested with
    $allModels = @('flux2_klein_4B', 'z_image_turbo', 'krea2_turbo', 'flux1_schnell', 'qwen_image_2_1_turbo', 'seedvr2',
                   'flux3_image_klein', 'moss_image_sft', 'ltx_video_2B', 'minimax_h3',
                   'ideogram_4_6_dev', 'kandinsky_image_sr', 'ming_image_0_2', 'wan2_2_5B')
    $interactive = [Environment]::UserInteractive -and -not [Console]::IsInputRedirected

    function Say([string]$text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
    function Ask([string]$question, [string]$default) {
        if (-not $interactive) { return $default }
        $answer = Read-Host $question
        if ([string]::IsNullOrWhiteSpace($answer)) { return $default }
        return $answer.Trim()
    }
    function Test-PortInUse([int]$port) {
        if (-not (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue)) { return $false }
        return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
    }
    function Wait-Url([string]$url, [int]$seconds) {
        $deadline = (Get-Date).AddSeconds($seconds)
        while ((Get-Date) -lt $deadline) {
            try {
                Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5 | Out-Null
                return $true
            } catch {
                Start-Sleep -Seconds 2
            }
        }
        return $false
    }
    # cmd reads a batch file in its code page; chcp 65001 on the second line makes it read the rest as
    # UTF-8, so folders with non-English names work. Written without a BOM, which cmd would not skip.
    function Write-Launcher([string]$path, [string[]]$lines) {
        $text = (@('@echo off', 'chcp 65001 >nul') + $lines) -join "`r`n"
        [IO.File]::WriteAllText($path, $text + "`r`n", (New-Object Text.UTF8Encoding $false))
    }
    # Closes a launcher's window and the programs it started from $dir. cmd reads a batch file from disk
    # line by line, so a window still running the old launcher must not see the file rewritten.
    function Stop-Launcher([string]$launcher, [string]$dir) {
        if (Get-Command Get-CimInstance -ErrorAction SilentlyContinue) {
            Get-CimInstance Win32_Process -Filter "Name = 'cmd.exe'" -ErrorAction SilentlyContinue |
                Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($launcher, [StringComparison]::OrdinalIgnoreCase) -ge 0 } |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        }
        Get-Process -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase) } |
            Stop-Process -Force -ErrorAction SilentlyContinue
    }
    function Add-StartMenuShortcut([string]$name, [string]$target) {
        try {
            $folder = Join-Path ([Environment]::GetFolderPath('Programs')) 'VigenFlow'
            New-Item -ItemType Directory -Force -Path $folder | Out-Null
            $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $folder "$name.lnk"))
            $shortcut.TargetPath = $target
            $shortcut.WorkingDirectory = Split-Path -Parent $target
            $shortcut.Save()
        } catch {
            Write-Host "  (no Start menu shortcut: $($_.Exception.Message))"
        }
    }

    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
        throw 'This installer is for 64-bit Windows. On Ubuntu, use docker/install.sh (see the README).'
    }
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    # --- NPU driver -------------------------------------------------------------------------------------
    if (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue) {
        $devices = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue)
        $npu = @($devices | Where-Object { $_.InstanceId -like 'PCI\VEN_1022&DEV_17F0*' })
        if (-not $npu) {
            if ($devices | Where-Object { $_.InstanceId -like 'PCI\VEN_1022&DEV_1502*' }) {
                throw 'This PC has a Ryzen 7040/8040-series NPU. VigenFlow needs a Ryzen AI 300-series (XDNA 2) NPU.'
            }
            throw 'No Ryzen AI 300-series NPU was found. VigenFlow needs one, with the NPU turned on in the BIOS.'
        }
        if ($npu[0].Status -ne 'OK') {
            throw ("The NPU has no working driver (Device Manager status: $($npu[0].Status)). Install the NPU driver from " +
                   'https://www.amd.com/en/support/download/drivers.html, restart, and run this installer again.')
        }
        Say 'NPU found, with its driver working'
    } else {
        Say 'Cannot check the NPU driver on this Windows version; continuing'
    }

    # --- Install folder ---------------------------------------------------------------------------------
    $stateFile = Join-Path (Join-Path $env:LOCALAPPDATA 'VigenFlow') 'install_folder.txt'
    $defaultRoot = Join-Path $env:USERPROFILE 'VigenFlow'
    if (Test-Path -LiteralPath $stateFile) { $defaultRoot = (Get-Content -LiteralPath $stateFile -Raw).Trim() }
    $root = $env:VIGENFLOW_DIR
    if (-not $root) {
        Write-Host "`nThe install folder needs room for the model weights: 5 to 212 GB, depending on the models`n(MiniMax H3 needs about 80 GB free while it is converted)."
        $root = Ask "Install folder [$defaultRoot]" $defaultRoot
    }
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    $root = (Resolve-Path -LiteralPath $root).Path
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $stateFile) | Out-Null
    Set-Content -LiteralPath $stateFile -Value $root
    $drive = (Get-Item -LiteralPath $root).PSDrive
    if ($drive -and $drive.Free) { Write-Host "  $root ($([math]::Floor($drive.Free / 1GB)) GB free)" } else { Write-Host "  $root" }
    $startServer = Join-Path $root 'Start VigenFlow.cmd'
    $startWebui = Join-Path $root 'Start OpenWebUI.cmd'

    # --- Latest release ---------------------------------------------------------------------------------
    Say 'Finding the latest VigenFlow release'
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/latest" -Headers @{ 'User-Agent' = 'vigenflow-install' }
    # Beta 5 names the package vgf_<version>_windows_amd64.zip, Beta 4 vgf-<version>-windows.zip and
    # earlier releases vigenflow_<version>_windows_amd64.zip.
    $asset = @($release.assets | Where-Object { $_.name -like 'vgf-*-windows.zip' -or $_.name -like '*_windows_amd64.zip' })[0]
    if (-not $asset) { throw "Release $($release.tag_name) has no Windows package." }
    $packageName = [IO.Path]::GetFileNameWithoutExtension($asset.name)
    $package = Join-Path $root $packageName
    $serverDir = Join-Path $package 'server_running'
    $server = Join-Path $serverDir 'vgf-serve.exe'

    # A vgf-serve.exe started from this folder holds the port and its files; stop it, and its window.
    Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like 'vgf-*-windows' -or $_.Name -like '*_windows_amd64' } |
        ForEach-Object { Stop-Launcher $startServer $_.FullName }
    if (Test-PortInUse $apiPort) {
        throw "Port $apiPort is in use, probably by a vgf-serve started from another folder. Close it and run this again."
    }

    if (Test-Path -LiteralPath $server) {
        Write-Host "  $packageName ($($release.tag_name)) is already installed"
    } else {
        $zip = Join-Path $root $asset.name
        $staging = Join-Path $root "$packageName.partial"
        Say "Downloading $($asset.name) ($([math]::Round($asset.size / 1MB)) MB)"
        & curl.exe -fL --retry 3 -o $zip $asset.browser_download_url
        if ($LASTEXITCODE -ne 0) { throw "The download failed (curl exit code $LASTEXITCODE)." }
        # The release's <zip>.sha256, when it has one, holds the zip's SHA-256 as its first word.
        $sumAsset = @($release.assets | Where-Object { $_.name -eq "$($asset.name).sha256" })[0]
        if ($sumAsset) {
            $expected = ((& curl.exe -fsSL --retry 3 $sumAsset.browser_download_url) -join ' ').Trim() -split '\s+' | Select-Object -First 1
            $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash
            if ($LASTEXITCODE -ne 0 -or -not $expected -or $actual -ne $expected.ToUpperInvariant()) {
                Remove-Item -LiteralPath $zip -Force
                throw "The downloaded $($asset.name) does not match $($sumAsset.name). Run this installer again."
            }
            Write-Host '  SHA-256 checked'
        }
        if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
        Expand-Archive -LiteralPath $zip -DestinationPath $staging
        if (Test-Path -LiteralPath $package) { Remove-Item -LiteralPath $package -Recurse -Force }
        Move-Item -LiteralPath (Join-Path $staging $packageName) -Destination $package
        Remove-Item -LiteralPath $staging, $zip -Recurse -Force
        Write-Host "  Installed $package"
    }

    # --- Models -----------------------------------------------------------------------------------------
    $weights = Join-Path $root 'all_model_weights'
    $models = $env:VIGENFLOW_MODELS
    if (-not $models) {
        Write-Host @'

Which models do you want to download?
  1) FLUX.2-klein-4B          8 GB   fastest (about 9 s per image), also edits images
  2) Z-Image-Turbo           12 GB
  3) Krea 2 Turbo            19 GB   has its own license, which you are asked to accept
  4) FLUX.1-schnell          27 GB
  5) Qwen Image 2.1 Turbo  19.6 GB   also edits images; has its own license, which you are asked to accept
  6) SeedVR2-3B             4.7 GB   upscales an image (not a text-to-image model)
  7) FLUX.3 image klein    11.4 GB   also edits images (up to 10 references); FLUX Kommunity License
                                     (non-commercial), which you are asked to accept. Needs Beta 6 or later
  8) MOSS-Image-SFT         16 GB   its default LoRA adds 1.2 GB on first use. Needs Beta 7 or later
  9) LTX-Video 2B         20.0 GB   text or a first image to video (MP4, up to 4 s); LTXV Open Weights
                                     License, which you are asked to accept. Needs Beta 8 or later
 10) MiniMax H3           69 GB   text or a first image to video with sound; converted on your PC (about
                                     80 GB free while converting). MiniMax H3 Community License, which you
                                     are asked to accept: no rights in the US, EU, UK or South Korea without
                                     MiniMax's approval (https://platform.minimax.io/h3-license). Needs v0.2.1
 11) Ideogram 4.6 dev     20 GB   also edits images (up to 10 references); Ideogram Non-Commercial Model
                                     Agreement, which you are asked to accept. Needs v0.2.2 or later
 12) Kandinsky ImageSR 2.0 5 GB   enhances (x1) or upscales (x2, x4) an image (not a text-to-image model).
                                     Needs v0.2.3 or later
 13) Ming-Image 0.2     22.5 GB   posters and designs with text, transparent backgrounds; also edits an
                                     image. Needs v0.2.4 or later
 14) Wan2.2 5B          14.4 GB   text or a first image to video (MP4, up to 5 s). Needs v0.2.4 or later
  a) all fourteen     about 274 GB
Models you already have are only updated.
'@
        $chosen = @()
        foreach ($choice in ((Ask 'Type the numbers separated by spaces [1]' '1') -split '[\s,]+')) {
            if ($choice -in @('a', 'all')) { $chosen = @('all'); break }
            if ($choice -match '^([1-9]|1[0-4])$') { $chosen += $allModels[[int]$choice - 1] }
            elseif ($choice) { throw "Unknown choice: $choice" }
        }
        $models = @($chosen | Select-Object -Unique) -join ','
    }
    if ($models -ne 'all') {
        foreach ($m in ($models -split ',')) {
            if ($m -notin $allModels) { throw "Unknown model $m (choose from: $($allModels -join ', '))" }
        }
    }
    # Asked now, so nothing waits for an answer after the long downloads.
    $webui = $env:VIGENFLOW_WEBUI
    if (-not $webui) {
        # VigenFlow has its own web UI; OpenWebUI adds a chat page on top of it.
        $webui = '0'
        if ((Ask 'Also install OpenWebUI, a chat page for VigenFlow (about 2 GB the first time)? [y/N]' 'n') -match '^[Yy]') { $webui = '1' }
    }

    Say 'Downloading the model weights (the first time takes a while; an interrupted download resumes)'
    # One run per model, with each model named (older releases leave some out otherwise):
    # --accept_license accepts every license in its run, so each acceptance stays with its own model.
    $selected = $allModels
    if ($models -ne 'all') { $selected = @($models -split ',') }
    $prepareOk = $true
    $catalog = Get-Content -LiteralPath (Join-Path (Join-Path $package 'prepare') 'prepare_models.jsonc') -Raw
    foreach ($m in $selected) {
        # A model newer than this release (FLUX.3 before Beta 6, MOSS before Beta 7, LTX-Video before Beta 8,
        # MiniMax H3 before v0.2.1, Ideogram before v0.2.2, Kandinsky before v0.2.3, Ming-Image and Wan2.2
        # before v0.2.4) is not in its catalog.
        if ($catalog -notmatch ('"id"\s*:\s*"' + [regex]::Escape($m) + '"')) {
            if ($models -ne 'all') {
                Write-Host "  $m is not in VigenFlow $($release.tag_name); it needs a newer release. Skipped."
                $prepareOk = $false
            }
            continue
        }
        $prepareArgs = @('--only', $m)
        if (($m -eq 'krea2_turbo' -and $env:VIGENFLOW_ACCEPT_KREA_LICENSE -eq 'yes') -or
            ($m -eq 'qwen_image_2_1_turbo' -and $env:VIGENFLOW_ACCEPT_QWEN_LICENSE -eq 'yes') -or
            ($m -eq 'flux3_image_klein' -and $env:VIGENFLOW_ACCEPT_FLUX3_LICENSE -eq 'yes') -or
            ($m -eq 'ltx_video_2B' -and $env:VIGENFLOW_ACCEPT_LTX_LICENSE -eq 'yes') -or
            ($m -eq 'minimax_h3' -and $env:VIGENFLOW_ACCEPT_MINIMAX_H3_LICENSE -eq 'yes') -or
            ($m -eq 'ideogram_4_6_dev' -and $env:VIGENFLOW_ACCEPT_IDEOGRAM_LICENSE -eq 'yes')) {
            $prepareArgs += '--accept_license'
        }
        & (Join-Path (Join-Path $package 'prepare') 'prepare_base.exe') @prepareArgs
        if ($LASTEXITCODE -ne 0) { $prepareOk = $false }
    }

    # A model folder exists only once its download is complete (prepare unpacks into <id>.partial first).
    $installed = @()
    if (Test-Path -LiteralPath $weights) {
        $folders = @(Get-ChildItem -LiteralPath $weights -Directory | ForEach-Object { $_.Name })
        $installed = @($allModels | Where-Object { $_ -in $folders })
    }
    if (-not $installed) { throw 'No model weights were downloaded; see the messages above.' }
    if (-not $prepareOk) { Say 'Some models were not downloaded (see above). Starting with the ones that are here.' }
    # z-image-turbo is vgf-serve's own default; otherwise the first image model that is here, and
    # an upscaler or a video model only when nothing else is here.
    $imageModels = @($installed | Where-Object {
        $_ -notin @('seedvr2', 'kandinsky_image_sr', 'ltx_video_2B', 'minimax_h3', 'wan2_2_5B') })
    $first = if ($imageModels) { $imageModels[0] } else { $installed[0] }
    $defaultModel = switch ($first) {
        'qwen_image_2_1_turbo' { 'qwen-image-2.1-turbo' }
        'ideogram_4_6_dev' { 'ideogram-4.6-dev' }
        'ming_image_0_2' { 'ming-image-0.2' }
        'wan2_2_5B' { 'wan2.2-5B' }
        'seedvr2' { 'seedvr2-3B' }
        'kandinsky_image_sr' { 'kandinsky-imagesr-2.0' }
        default { $first -replace '_', '-' }
    }
    if ('z_image_turbo' -in $installed) { $defaultModel = 'z-image-turbo' }

    # --- Start VigenFlow --------------------------------------------------------------------------------
    Write-Launcher $startServer @(
        'title VigenFlow server'
        "cd /d `"$serverDir`""
        ".\vgf-serve.exe --model $defaultModel"  # .\ also works where NoDefaultCurrentDirectoryInExePath is set
        'if errorlevel 1 pause'
    )
    Add-StartMenuShortcut 'VigenFlow server' $startServer
    Say "Starting VigenFlow in its own window (default model: $defaultModel)"
    Start-Process -FilePath $startServer -WorkingDirectory $root
    if (-not (Wait-Url "http://127.0.0.1:$apiPort/v1/models" 60)) {
        throw 'VigenFlow did not start; see the messages in its window.'
    }

    # --- OpenWebUI --------------------------------------------------------------------------------------
    $webuiUrl = ''
    if ($webui -eq '1') {
        $webuiDir = Join-Path $root 'openwebui'
        $uvDir = Join-Path $webuiDir 'uv'
        $uv = Join-Path $uvDir 'uv.exe'
        $dataDir = Join-Path $webuiDir 'data'
        New-Item -ItemType Directory -Force -Path $dataDir | Out-Null
        if (-not (Test-Path -LiteralPath $uv)) {
            Say 'Downloading uv, which runs OpenWebUI with its own Python'
            $uvZip = Join-Path $webuiDir 'uv.zip'
            & curl.exe -fL --retry 3 -o $uvZip 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'
            if ($LASTEXITCODE -ne 0) { throw "The uv download failed (curl exit code $LASTEXITCODE)." }
            Expand-Archive -LiteralPath $uvZip -DestinationPath $uvDir -Force
            Remove-Item -LiteralPath $uvZip -Force
        }
        # An OpenWebUI started from this folder keeps running: it needs no restart for new models.
        $portFile = Join-Path $webuiDir 'port.txt'
        $running = @(Get-Process -ErrorAction SilentlyContinue |
            Where-Object { $_.Path -and $_.Path.StartsWith($webuiDir, [StringComparison]::OrdinalIgnoreCase) })
        if ($running -and (Test-Path -LiteralPath $portFile)) {
            $webuiUrl = "http://localhost:$((Get-Content -LiteralPath $portFile -Raw).Trim())"
            Say "OpenWebUI is already running at $webuiUrl"
        }
    }
    if ($webui -eq '1' -and -not $webuiUrl) {
        Stop-Launcher $startWebui $webuiDir
        $webuiPort = 8080
        while (Test-PortInUse $webuiPort) { $webuiPort++ }
        Set-Content -LiteralPath $portFile -Value $webuiPort
        # The connection settings apply on OpenWebUI's first start; later it keeps them in its data folder.
        # It keeps its secret key in the folder it starts in, so it starts in the data folder.
        Write-Launcher $startWebui @(
            'title OpenWebUI for VigenFlow'
            "set `"UV_CACHE_DIR=$(Join-Path $webuiDir 'cache')`""
            "set `"UV_PYTHON_INSTALL_DIR=$(Join-Path $webuiDir 'python')`""
            "set `"DATA_DIR=$dataDir`""
            'set "ENABLE_OLLAMA_API=False"'
            "set `"OPENAI_API_BASE_URL=http://127.0.0.1:$apiPort/v1`""
            'set "OPENAI_API_KEY=vigenflow"'
            'set "ENABLE_IMAGE_GENERATION=True"'
            'set "IMAGE_GENERATION_ENGINE=openai"'
            "set `"IMAGES_OPENAI_API_BASE_URL=http://127.0.0.1:$apiPort/v1`""
            'set "IMAGES_OPENAI_API_KEY=vigenflow"'
            "cd /d `"$dataDir`""
            "`"$uv`" tool run --python 3.11 open-webui@$webuiVersion serve --host 127.0.0.1 --port $webuiPort"
            'if errorlevel 1 pause'
        )
        Add-StartMenuShortcut 'OpenWebUI for VigenFlow' $startWebui
        Say "Starting OpenWebUI on port $webuiPort in its own window"
        Write-Host '  The first start downloads OpenWebUI and its Python, which takes several minutes. This window'
        Write-Host '  waits until it is ready (up to 20 minutes), then opens it in your browser.'
        Start-Process -FilePath $startWebui -WorkingDirectory $root
        $webuiUrl = "http://localhost:$webuiPort"
        if (Wait-Url "http://127.0.0.1:$webuiPort/health" 1200) {
            Start-Process $webuiUrl
        } else {
            Say "OpenWebUI is still starting; open $webuiUrl once its window shows that it is running"
        }
    }

    # --- Done -------------------------------------------------------------------------------------------
    $uiUrl = "http://127.0.0.1:$apiPort/"
    Say 'VigenFlow is running'
    Write-Host "  Models downloaded: $($installed -join ', ')"
    Write-Host "  Web UI: $uiUrl (pick a model, type a prompt, generate)"
    if ($webuiUrl) {
        Write-Host "  OpenWebUI: open $webuiUrl, create an account (the first one is the admin), start a chat with a"
        Write-Host '  VigenFlow model and turn on Image under Integrations in the message box.'
    } else {
        Start-Process $uiUrl
        Write-Host "  To use OpenWebUI instead, connect it to http://127.0.0.1:$apiPort/v1 as in the VigenFlow README."
    }
    Write-Host '  LoRA styles: paste your Civitai API key into "civitai_token" in'
    Write-Host "  $(Join-Path $serverDir 'exe_models')\<model>\loras.jsonc, and add or remove entries there."
    Write-Host ''
    Write-Host '  After a restart, start VigenFlow (and OpenWebUI) again from the Start menu, under VigenFlow,'
    Write-Host "  or with the .cmd files in $root."
    Write-Host '  Update, or add models: run this installer again.'
}

try {
    Install-VigenFlow
} catch {
    Write-Host "`nError: $($_.Exception.Message)" -ForegroundColor Red
}
