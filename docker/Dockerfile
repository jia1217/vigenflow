# VigenFlow server image: the published Ubuntu release package (vgf-serve with its built-in browser UI,
# the NPU image model workers, the SeedVR2-3B and Kandinsky ImageSR upscalers and the LTX-Video 2B, MiniMax H3 and
# Wan2.2 5B video workers,
# their NPU files and the weight downloader) on Ubuntu 24.04 with XRT and ffmpeg (the video workers write
# their MP4 with it; MiniMax H3 adds an AAC soundtrack).
# The model weights are not in the image; `prepare` downloads them into a volume mounted at
# /opt/vigenflow/all_model_weights. The host needs only the amdxdna driver: XRT is in the image.
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t vigenflow .
#
# For another release, set VIGENFLOW_VERSION and PACKAGE_SHA256 (the release asset's sha256 digest).
# How to run it: docs/docker.md.

ARG BASE_IMAGE=ubuntu:24.04

FROM ${BASE_IMAGE} AS package

ARG XRT_PPA=ppa:lemonade-team/stable
ARG VIGENFLOW_VERSION=0.2.5
ARG PACKAGE_URL=https://github.com/jia1217/vigenflow/releases/download/v${VIGENFLOW_VERSION}/vgf_${VIGENFLOW_VERSION}_ubuntu_amd64.zip
ARG PACKAGE_SHA256=3d5bc1b91f4b667074dc6296f81106e91eed2f6e70fc41bffcd7cd02993d828f
ENV DEBIAN_FRONTEND=noninteractive

# The XRT PPA is added here so that the runtime stage can copy its apt source.
RUN apt-get update \
    && apt-get install -y ca-certificates curl unzip software-properties-common \
    && add-apt-repository -y "$XRT_PPA" \
    && rm -rf /var/lib/apt/lists/*

# The zip holds one folder; it becomes /out/vigenflow whatever its name.
RUN set -eu; \
    curl -fsSL --retry 3 -o /tmp/vigenflow.zip "$PACKAGE_URL"; \
    echo "$PACKAGE_SHA256  /tmp/vigenflow.zip" | sha256sum --check --quiet; \
    mkdir -p /tmp/unpacked /out; \
    unzip -q /tmp/vigenflow.zip -d /tmp/unpacked; \
    set -- /tmp/unpacked/*; \
    test "$#" -eq 1; \
    test "$(cat "$1/VERSION")" = "$VIGENFLOW_VERSION"; \
    mv "$1" /out/vigenflow; \
    rm -rf /tmp/vigenflow.zip /tmp/unpacked


FROM ${BASE_IMAGE}

LABEL org.opencontainers.image.title="VigenFlow"
LABEL org.opencontainers.image.description="FLUX, Ideogram, Ming-Image, MiniMax-H3-Image, MOSS, Z-Image, Krea 2 and Qwen Image generation and editing with live preview, SeedVR2 and Kandinsky ImageSR upscaling, and Wan2.2, LTX-Video and MiniMax H3 (with sound) text-to-video and image-to-video on the AMD Ryzen AI NPU, with a built-in browser UI and an OpenAI-compatible API"
LABEL org.opencontainers.image.source="https://github.com/jia1217/vigenflow"
LABEL org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# The XRT PPA's apt source with its signing key, as add-apt-repository wrote it in the package stage.
COPY --from=package /etc/apt/sources.list.d/ /etc/apt/sources.list.d/

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libxrt-npu2 \
        libboost-program-options1.83.0 \
        libgomp1 \
        libjpeg-turbo8 \
        libssl3t64 \
        libpng16-16t64 \
        curl \
        ffmpeg \
        tini \
    && rm -rf /var/lib/apt/lists/*

# The installed packages and the source packages they come from, for the GPL source offer in
# docker/THIRD_PARTY_SOFTWARE.txt (see docs/docker.md, "Third-party software in the image").
COPY docker/THIRD_PARTY_SOFTWARE.txt /opt/vigenflow/third_party/README.txt
RUN dpkg-query -W -f='${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\n' \
        | sort > /opt/vigenflow/third_party/packages.tsv \
    && grep -q '^ffmpeg\s' /opt/vigenflow/third_party/packages.tsv

COPY --from=package /out/vigenflow /opt/vigenflow/app
COPY docker/entrypoint.sh /usr/local/bin/vigenflow

# images/ is where the workers write their PNGs, so any --user can run the server. The workers need
# AVX-512 (as on every Ryzen AI 300-series CPU), so they run only when the build machine has it.
RUN set -eu; \
    chmod 0755 /usr/local/bin/vigenflow; \
    mkdir -p /opt/vigenflow/app/server_running/images; \
    chmod 1777 /opt/vigenflow/app/server_running/images; \
    mkdir -p /opt/vigenflow/all_model_weights; \
    cd /opt/vigenflow/app; \
    sha256sum --check --quiet SHA256SUMS; \
    for binary in server_running/vgf-serve server_running/exe_models/*/run.exe prepare/prepare_base.exe; do \
        dependencies="$(ldd "$binary")"; \
        if printf '%s\n' "$dependencies" | grep -q 'not found'; then \
            printf 'Missing runtime libraries for %s:\n%s\n' "$binary" "$dependencies" >&2; exit 1; \
        fi; \
    done; \
    if grep -qw avx512f /proc/cpuinfo; then \
        for worker in server_running/exe_models/*/run.exe; do \
            "$worker" --help >/dev/null; \
        done; \
    else \
        echo "This build machine has no AVX-512, which the workers need: skipping their --help check."; \
    fi; \
    test ! -e server_running/lib; \
    test -d all_npu_files/qwen_image_21; \
    test -d all_npu_files/flux3_image_klein; \
    test -d all_npu_files/ideogram_4_6_dev; \
    test -d all_npu_files/moss_image_sft; \
    test -d all_npu_files/ltx_video_2B; \
    test -d all_npu_files/minimax_h3; \
    test -d all_npu_files/minimax_h3_image; \
    test -d all_npu_files/kandinsky_image_sr; \
    test -d all_npu_files/ming_image_0_2; \
    test -d all_npu_files/wan2_2_5B; \
    encoders="$(ffmpeg -hide_banner -encoders)"; \
    printf '%s\n' "$encoders" | grep -qw libx264; \
    printf '%s\n' "$encoders" | grep -qw aac

WORKDIR /opt/vigenflow/app/server_running
EXPOSE 11283

# tini is PID 1: vgf-serve installs no signal handlers, so as PID 1 it would ignore docker stop.
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/vigenflow"]
CMD ["serve"]
