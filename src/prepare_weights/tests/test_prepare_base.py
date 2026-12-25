"""Run prepare_base.exe against a local Hugging Face fixture; no models, network or credentials needed.

python3 tests/test_prepare_base.py ./prepare_base.exe              (Ubuntu)
python tests\\test_prepare_base.py vigenflow_win\\prepare_base.exe  (Windows, after build_windows.bat)
"""
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.parse

COMMIT = "a" * 40
# The cache folder names the commit by 12 hex digits on Windows (path length), by all 40 elsewhere.
COMMIT_DIR = COMMIT[:12] if sys.platform == "win32" else COMMIT
TOKEN = "hf_prepare_base_fixture_only"


def main():
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "prepare_base.exe").resolve()
    qwen_notices = Path(__file__).resolve().parents[3] / "model_licenses/qwen_image_2_1_turbo"
    repos = {}
    requests = []
    entered, release = threading.Event(), threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
            if self.headers.get("Authorization") != "Bearer " + TOKEN:
                self.send_error(401)
                return
            requests.append((path, self.headers.get("Range")))
            if path.startswith("/api/models/"):
                repo = path[len("/api/models/"):].split("/revision/")[0]
                if repo == "fixture/blocked":
                    entered.set()
                    release.wait(20)
                    self.send_error(404)
                    return
                if repo not in repos:
                    self.send_error(404)
                    return
                data = json.dumps({"sha": COMMIT, "siblings": [
                    {"rfilename": name, "size": len(blob), "blobId": hashlib.sha256(blob).hexdigest()}
                    for name, blob in repos[repo].items()
                ]}).encode()
            else:
                repo, name = path.lstrip("/").split("/resolve/" + COMMIT + "/", 1)
                data = repos[repo][name]
            size = len(data)
            range_header = self.headers.get("Range")
            if range_header:
                start, end = range_header.removeprefix("bytes=").split("-")
                start, end = int(start), int(end) if end else size - 1
                data = data[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # Unicode, spaces, shell metacharacters and an environment-variable-looking name in every path.
        with tempfile.TemporaryDirectory(prefix="prepare base ") as temporary:
            root = Path(temporary) / "models 权重 & %VGF_TEST_MARKER%"
            bindir = root / "bin"
            bindir.mkdir(parents=True)
            shutil.copy2(binary, bindir / "prepare_base.exe")
            env = os.environ.copy()
            env.update(HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}", HF_TOKEN=TOKEN,
                       HF_HOME=str(root / "hf home"), HF_HUB_CACHE=str(root / "hf home/hub"),
                       VGF_TEST_MARKER="must-not-expand", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
            cwd = root / "unrelated cwd"
            cwd.mkdir()

            def run(*options, expected=0, stdin_text=None, argv0=None):
                result = subprocess.run([argv0 or str(bindir / "prepare_base.exe"), *map(str, options)],
                                        executable=str(bindir / "prepare_base.exe"), cwd=cwd, env=env, text=True, encoding="utf-8",
                                        input=stdin_text, stdin=None if stdin_text is not None else subprocess.DEVNULL,
                                        capture_output=True, timeout=60)
                if result.returncode != expected:
                    raise AssertionError(f"{options}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
                return result.stdout + result.stderr

            def write_config(models):
                (bindir / "prepare_models.jsonc").write_text(
                    "// comments are allowed\n" + json.dumps({"weights_root": "../weights", "models": models}),
                    encoding="utf-8")

            tiny = {"id": "tiny", "recipe": "flux2_klein_4b", "source": "fixture/source",
                    "packed_repo": "fixture/packed", "packed_path": "tiny"}
            write_config([tiny])
            assert "--pack" in run("--help")
            run("--unknown", expected=2)

            # A model folder to pack. Every byte value in the large file catches text-mode pipe corruption.
            weights = root / "weights/tiny"
            (weights / "sub dir").mkdir(parents=True)
            (weights / "sub dir/small.bin").write_bytes(b"\x00\r\n\x1a\xff" * 100)
            (weights / "sub dir/参数.bin").write_bytes(b"unicode payload filename")
            (weights / "tokenizer.json").write_bytes(b'{"fixture":true}\r\n')
            (weights / "large.bin").write_bytes(bytes(range(256)) * ((65 << 20) // 256))
            packed = root / "packed"
            run("--pack", "--pack_dir", packed, "--shard_gb", "0.01")
            blobs = {"tiny/" + p.name: p.read_bytes() for p in (packed / "tiny").iterdir() if p.is_file()}
            shards = sorted(name for name in blobs if name.endswith(".safetensors"))
            assert len(shards) > 1 and "tiny/model.safetensors.index.json" in blobs, sorted(blobs)
            repos["fixture/packed"] = blobs
            print("PASS: help, unknown option, config next to the exe, Unicode paths, pack into shards", flush=True)

            # Resume an interrupted install: a small shard is already unpacked, and the large shard's
            # parallel ranges are partly downloaded.
            large_name = next(name for name, blob in blobs.items() if len(blob) >= 64 << 20)
            large = blobs[large_name]
            unpacked = next(name for name in shards if name != large_name)
            downloaded = root / "downloaded"
            stage = downloaded / "tiny.partial"
            stage.mkdir(parents=True)
            first = blobs[unpacked]
            header_len = struct.unpack_from("<Q", first)[0]
            for name, info in json.loads(first[8:8 + header_len]).items():
                if name == "__metadata__":
                    continue
                out = stage / name
                out.parent.mkdir(parents=True, exist_ok=True)
                begin, end = info["data_offsets"]
                out.write_bytes(first[8 + header_len + begin:8 + header_len + end])
            (stage / ".prepare_base_progress.json").write_text(json.dumps({
                "blobs": {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()},
                "done": [unpacked],
            }))
            partial = downloaded / ".hf_sources/fixture--packed" / COMMIT_DIR / (large_name + ".partial")
            partial.parent.mkdir(parents=True)
            with partial.open("wb") as f:
                f.write(large[:19])
                f.truncate(len(large))
            Path(str(partial) + ".ranges").write_text(json.dumps({"size": len(large), "done": [19, 0, 0, 0]}))
            log = run("--weights_root", downloaded, "--connections", "4")
            assert "resuming: 1" in log, log
            assert any(path.endswith(large_name) and byte_range and byte_range.startswith("bytes=19-")
                       for path, byte_range in requests), (requests, log)
            for original in weights.rglob("*"):
                if original.is_file():
                    assert original.read_bytes() == (downloaded / "tiny" / original.relative_to(weights)).read_bytes(), original
            assert (downloaded / "tiny/prepare_manifest.json").is_file()
            assert not stage.exists() and not (downloaded / ".hf_sources").exists()
            assert "up to date" in run("--weights_root", downloaded)
            print("PASS: download, shard and range resume, byte-exact unpack, cleanup, up to date", flush=True)

            # Started by name, as from PATH: the config is still the one next to the exe, not in the cwd.
            shutil.rmtree(weights)
            log = run(argv0="prepare_base.exe")
            assert f"weights root: {root / 'weights'}" in log, log
            assert (weights / "large.bin").read_bytes() == (downloaded / "tiny/large.bin").read_bytes()
            print("PASS: config and weights root found from the exe's own folder", flush=True)

            # A Krea model asks for its license first; no answer or another answer downloads nothing.
            krea = dict(tiny, id="krea2_turbo", recipe="krea2_turbo", source="krea/fixture")
            write_config([krea])
            krea_root = root / "krea weights"
            for answer in (None, "no\n"):
                log = run("--weights_root", krea_root, expected=1, stdin_text=answer)
                assert "own license" in log and "not accepted" in log, log
                assert not (krea_root / "krea2_turbo").exists() and not (krea_root / ".hf_sources").exists(), log
            log = run("--weights_root", krea_root, stdin_text="  I AGREE \n")
            assert (krea_root / "krea2_turbo/large.bin").is_file(), log
            assert "up to date" in run("--weights_root", krea_root, "--accept_license")
            shutil.rmtree(krea_root / "krea2_turbo")
            log = run("--weights_root", krea_root, "--accept_license")
            assert "accepted with --accept_license" in log and (krea_root / "krea2_turbo/large.bin").is_file(), log
            print("PASS: license prompt (no input, refusal, I agree, --accept_license)", flush=True)

            # Qwen uses one repo-root package for both tasks, including all CPU and NPU stage files.
            qwen = dict(id="qwen_image_2_1_turbo", recipe="qwen_image_2_1_turbo",
                        source="Qwen/Qwen-Image-2.1-Turbo", packed_repo="fixture/qwen",
                        packed_revision="main", packed_path="", enabled=False)
            write_config([qwen])
            qwen_source_root = root / "qwen source"
            qwen_source = qwen_source_root / qwen["id"]
            for stage_name in ("text_encoder", "denoising", "vision", "vae_encoder", "vae_decoder"):
                stage_folder = qwen_source / stage_name
                stage_folder.mkdir(parents=True)
                (stage_folder / "weights.bin").write_bytes(bytes(range(256)) + stage_name.encode())
                (stage_folder / "config.json").write_text('{"fixture":true}', encoding="utf-8")
            for name in ("LICENSE", "Notice"):
                shutil.copyfile(qwen_notices / name, qwen_source / name)
            (qwen_source / "prepare_manifest.json").write_text(json.dumps({
                "id": qwen["id"], "recipe": qwen["recipe"], "recipe_version": 1,
                "source": qwen["source"], "commit": "b" * 40,
            }), encoding="utf-8")
            qwen_packed = root / "qwen packed"
            qwen_root = root / "qwen installed"
            qwen_args = ("--weights_root", qwen_root, "--only", qwen["id"])

            def pack_qwen():
                run("--pack", "--only", qwen["id"], "--weights_root", qwen_source_root,
                    "--pack_dir", qwen_packed, "--shard_gb", "0.000005")
                repos[qwen["packed_repo"]] = {
                    p.name: p.read_bytes() for p in (qwen_packed / qwen["id"]).iterdir() if p.is_file()
                }

            pack_qwen()
            before = len(requests)
            run("--weights_root", qwen_root)
            assert len(requests) == before, "disabled Qwen must not resolve or download"
            for answer in (None, "no\n"):
                before = len(requests)
                log = run(*qwen_args, expected=1, stdin_text=answer)
                assert "Qwen RESEARCH LICENSE AGREEMENT" in log and "Research/evaluation only" in log, log
                assert "https://huggingface.co/fixture/qwen/blob/main/LICENSE" in log, log
                assert "not accepted" in log and not (qwen_root / qwen["id"]).exists(), log
                assert not any(path.endswith(".safetensors") for path, _ in requests[before:]), requests[before:]
                assert not (qwen_root / ".hf_sources").exists(), log
            run(*qwen_args, stdin_text="I agree\n")
            installed = qwen_root / qwen["id"]
            for original in qwen_source.rglob("*"):
                if original.is_file() and original.name != "prepare_manifest.json":
                    assert original.read_bytes() == (installed / original.relative_to(qwen_source)).read_bytes(), original
            manifest = json.loads((installed / "prepare_manifest.json").read_text())
            assert manifest["packed"]["repo"] == "fixture/qwen" and manifest["packed"]["path"] == ""
            log = run(*qwen_args)
            assert "up to date" in log and "type I agree" not in log, log
            shutil.rmtree(installed)
            assert "accepted with --accept_license" in run(*qwen_args, "--accept_license")
            print("PASS: Qwen disabled default, explicit selection, license acceptance, all stages and notices", flush=True)

            # A different output id still gets the Qwen prompt by source, without affecting other Qwen models.
            renamed = dict(qwen, id="custom_edit", recipe="custom_edit", enabled=True)
            write_config([renamed])
            assert "not accepted" in run("--weights_root", qwen_root, expected=1)
            assert not (qwen_root / renamed["id"]).exists()
            write_config([qwen])

            # Do not publish a package without notices, or replace an installed model with such a download.
            for missing in ("LICENSE", "Notice"):
                data = (qwen_source / missing).read_bytes()
                (qwen_source / missing).unlink()
                log = run("--pack", "--only", qwen["id"], "--weights_root", qwen_source_root,
                          "--pack_dir", root / "invalid pack", expected=1)
                assert "missing or empty " + missing in log, log
                assert not (root / "invalid pack" / qwen["id"]).exists(), log
                (qwen_source / missing).write_bytes(data)
                original_index = repos["fixture/qwen"]["model.safetensors.index.json"]
                invalid_index = json.loads(original_index)
                del invalid_index["weight_map"][missing]
                repos["fixture/qwen"]["model.safetensors.index.json"] = json.dumps(invalid_index).encode()
                before = len(requests)
                log = run(*qwen_args, "--force", "--accept_license", expected=1)
                assert "must include " + missing in log, log
                assert not any(path.endswith(".safetensors") for path, _ in requests[before:]), requests[before:]
                assert (installed / missing).read_bytes() == data
                repos["fixture/qwen"]["model.safetensors.index.json"] = original_index

            # Even a structurally valid index cannot install an empty license file.
            (qwen_source / "LICENSE").write_bytes(b"")
            log = run("--pack", "--only", qwen["id"], "--weights_root", qwen_source_root,
                      "--pack_dir", root / "invalid pack", expected=1)
            assert "missing or empty LICENSE" in log, log
            # Pack with a neutral fixture id to exercise validation after unpack, not only before pack.
            write_config([dict(qwen, recipe="fixture", source="fixture", id="unchecked")])
            shutil.copytree(qwen_source, qwen_source_root / "unchecked")
            run("--pack", "--only", "unchecked", "--weights_root", qwen_source_root,
                "--pack_dir", qwen_packed)
            repos["fixture/qwen"] = {p.name: p.read_bytes() for p in (qwen_packed / "unchecked").iterdir()}
            write_config([qwen])
            log = run(*qwen_args, "--force", "--accept_license", expected=1)
            assert "missing or empty LICENSE" in log, log
            assert (installed / "LICENSE").read_bytes() == (qwen_notices / "LICENSE").read_bytes()
            print("PASS: Qwen source detection, missing/empty notices rejected, existing installation preserved", flush=True)

            # FLUX.3 image klein: the FLUX Kommunity License prompt, and LICENSE and Notice kept like Qwen's.
            flux3 = dict(id="flux3_image_klein", recipe="flux3_image_klein", source="black-forest-labs/flux-3-image-klein",
                         packed_repo="fixture/flux3", packed_revision="main", packed_path="", enabled=True)
            write_config([flux3])
            f3_source_root = root / "flux3 source"
            f3_source = f3_source_root / flux3["id"]
            for stage_name in ("dit", "text_encoder", "vae_decoder"):
                (f3_source / stage_name).mkdir(parents=True)
                (f3_source / stage_name / "w_BFP.bin").write_bytes(bytes(range(256)) * 2 + stage_name.encode())
            (f3_source / "LICENSE").write_text("FLUX Kommunity License fixture", encoding="utf-8")
            (f3_source / "Notice").write_text("FLUX.3 conversion notice fixture", encoding="utf-8")
            (f3_source / "prepare_manifest.json").write_text(json.dumps({
                "id": flux3["id"], "recipe": flux3["recipe"], "recipe_version": 1,
                "source": flux3["source"], "commit": "d" * 40,
            }), encoding="utf-8")
            f3_packed = root / "flux3 packed"
            run("--pack", "--only", flux3["id"], "--weights_root", f3_source_root,
                "--pack_dir", f3_packed, "--shard_gb", "0.000001")
            repos["fixture/flux3"] = {p.name: p.read_bytes() for p in (f3_packed / flux3["id"]).iterdir() if p.is_file()}
            f3_root = root / "flux3 installed"
            log = run("--weights_root", f3_root, expected=1)
            assert "FLUX Kommunity License" in log and "https://bfl.ai/licensing" in log, log
            assert "https://huggingface.co/fixture/flux3/blob/main/LICENSE" in log, log
            assert "not accepted" in log and not (f3_root / flux3["id"]).exists(), log
            run("--weights_root", f3_root, stdin_text="I agree\n")
            f3_installed = f3_root / flux3["id"]
            for original in f3_source.rglob("*"):
                if original.is_file() and original.name != "prepare_manifest.json":
                    assert original.read_bytes() == (f3_installed / original.relative_to(f3_source)).read_bytes(), original
            log = run("--weights_root", f3_root)
            assert "up to date" in log and "type I agree" not in log, log
            shutil.rmtree(f3_installed)
            assert "accepted with --accept_license" in run("--weights_root", f3_root, "--accept_license")
            original_index = repos["fixture/flux3"]["model.safetensors.index.json"]
            invalid_index = json.loads(original_index)
            del invalid_index["weight_map"]["Notice"]
            repos["fixture/flux3"]["model.safetensors.index.json"] = json.dumps(invalid_index).encode()
            log = run("--weights_root", f3_root, "--force", "--accept_license", expected=1)
            assert "packed index must include Notice" in log, log
            assert (f3_installed / "Notice").is_file()
            repos["fixture/flux3"]["model.safetensors.index.json"] = original_index
            (f3_source / "Notice").unlink()
            log = run("--pack", "--only", flux3["id"], "--weights_root", f3_source_root,
                      "--pack_dir", root / "invalid pack", expected=1)
            assert "missing or empty Notice" in log, log
            print("PASS: FLUX.3 license prompt and acceptance, all stages, notices required", flush=True)

            # SeedVR2: opt-in, Apache 2.0 (no prompt). v0.2.1 ships its LICENSE and Notice but does not check them.
            seedvr2 = dict(id="seedvr2", recipe="seedvr2", source="ByteDance-Seed/SeedVR2-3B",
                           packed_repo="fixture/seedvr2", packed_revision="main", packed_path="", enabled=False)
            write_config([seedvr2])
            sv_source_root = root / "seedvr2 source"
            sv_source = sv_source_root / seedvr2["id"]
            for stage_name in ("dit", "vae_encoder", "vae_decoder"):
                (sv_source / stage_name).mkdir(parents=True)
                (sv_source / stage_name / "w_BFP.bin").write_bytes(bytes(range(256)) * 3 + stage_name.encode())
            (sv_source / "pos_emb_bf16.bin").write_bytes(bytes(range(255, -1, -1)))
            (sv_source / "LICENSE").write_text("Apache License 2.0 fixture", encoding="utf-8")
            (sv_source / "Notice").write_text("SeedVR2 conversion notice fixture", encoding="utf-8")
            (sv_source / "prepare_manifest.json").write_text(json.dumps({
                "id": "seedvr2", "recipe": "seedvr2", "recipe_version": 1,
                "source": seedvr2["source"], "commit": "c" * 40,
            }), encoding="utf-8")
            sv_packed = root / "seedvr2 packed"
            run("--pack", "--only", "seedvr2", "--weights_root", sv_source_root,
                "--pack_dir", sv_packed, "--shard_gb", "0.000001")
            repos["fixture/seedvr2"] = {p.name: p.read_bytes() for p in (sv_packed / "seedvr2").iterdir() if p.is_file()}
            sv_root = root / "seedvr2 installed"
            sv_args = ("--weights_root", sv_root, "--only", "seedvr2")
            before = len(requests)
            run("--weights_root", sv_root)
            assert len(requests) == before, "disabled SeedVR2 must not resolve or download"
            log = run(*sv_args)
            assert "type I agree" not in log and "own license" not in log, log
            sv_installed = sv_root / "seedvr2"
            for original in sv_source.rglob("*"):
                if original.is_file() and original.name != "prepare_manifest.json":
                    assert original.read_bytes() == (sv_installed / original.relative_to(sv_source)).read_bytes(), original
            assert "up to date" in run(*sv_args)
            print("PASS: SeedVR2 disabled default, --only without a prompt, all stages", flush=True)

            # Use the shipped catalog for LTX so this also checks the worker id, repo and packed path.
            ltx_id = "ltx_video_2B"
            ltx_repo = "Kelsey1217/LTX-Video-2B-0.9.8-distilled-T2V-I2V-NPU-BFP16"
            ltx_options = ("--config", Path(__file__).resolve().parents[1] / "prepare_models.jsonc", "--only", ltx_id)
            ltx_source = root / "ltx source" / ltx_id
            ltx_packed = root / "ltx packed"
            ltx_installed = root / "ltx installed" / ltx_id
            pack_ltx = (*ltx_options, "--pack", "--weights_root", ltx_source.parent, "--pack_dir", ltx_packed)
            install_ltx = (*ltx_options, "--weights_root", ltx_installed.parent)
            vae = Path("vae/ltxv-2b-0.9.8-distilled.safetensors")
            (ltx_source / vae.parent).mkdir(parents=True)
            (ltx_source / vae).write_bytes(b"encoder and decoder")
            for name in ("LICENSE", "LICENSE-T5", "Notice"):
                (ltx_source / name).write_text(name + " fixture", encoding="utf-8")
            manifest = {"id": "ltx_video", "recipe": "ltx_video", "recipe_version": 2,
                        "source": "Lightricks/LTX-Video", "commit": "8984fa25007f376c1a299016d0957a37a2f797bb"}
            (ltx_source / "prepare_manifest.json").write_text(json.dumps(manifest))
            run(*pack_ltx)
            repos[ltx_repo] = {p.name: p.read_bytes() for p in (ltx_packed / ltx_id).iterdir()}

            before = len(requests)
            log = run(*install_ltx, stdin_text="no\n", expected=1)
            assert "LTXV Open Weights License" in log and "not accepted" in log, log
            assert not any(path.endswith(".safetensors") for path, _ in requests[before:])
            assert not ltx_installed.exists()
            run(*install_ltx, stdin_text="I agree\n")
            for relative in (vae, "LICENSE", "LICENSE-T5", "Notice"):
                assert (ltx_installed / relative).read_bytes() == (ltx_source / relative).read_bytes()

            # Beta 8 used the same source commit but recipe version 1 and a decoder-only VAE.
            old_manifest = dict(manifest, recipe_version=1, packed={
                "repo": "Kelsey1217/LTX-Video-2B-0.9.8-distilled-NPU-BFP16", "blobs": {},
            })
            (ltx_installed / "prepare_manifest.json").write_text(json.dumps(old_manifest))
            (ltx_installed / vae).write_bytes(b"decoder only")
            log = run(*install_ltx, "--accept_license")
            assert "accepted with --accept_license" in log and (ltx_installed / vae).read_bytes() == b"encoder and decoder", log
            assert json.loads((ltx_installed / "prepare_manifest.json").read_text())["recipe_version"] == 2
            assert "up to date" in run(*install_ltx)

            index = json.loads(repos[ltx_repo]["model.safetensors.index.json"])
            del index["weight_map"]["LICENSE-T5"]
            repos[ltx_repo]["model.safetensors.index.json"] = json.dumps(index).encode()
            log = run(*install_ltx, "--force", "--accept_license", expected=1)
            assert "packed index must include LICENSE-T5" in log, log
            assert (ltx_installed / "LICENSE-T5").read_bytes() == (ltx_source / "LICENSE-T5").read_bytes()
            (ltx_source / "LICENSE-T5").write_bytes(b"")
            assert "missing or empty LICENSE-T5" in run(*pack_ltx, expected=1)
            print("PASS: LTX-Video catalog, license, Beta 8 upgrade and T5 notice validation", flush=True)

            # Ideogram: the shipped catalog entry with the repo's own license files. It holds the FLUX.2 Klein VAE,
            # so LICENSE-FLUX.2-VAE is required too.
            ideo_id = "ideogram_4_6_dev"
            ideo_repo = "Kelsey1217/Ideogram-4.6-dev-NPU-BFP16"
            ideo_options = ("--config", Path(__file__).resolve().parents[1] / "prepare_models.jsonc", "--only", ideo_id)
            ideo_source = root / "ideogram source" / ideo_id
            ideo_packed = root / "ideogram packed"
            ideo_installed = root / "ideogram installed" / ideo_id
            pack_ideo = (*ideo_options, "--pack", "--weights_root", ideo_source.parent, "--shard_gb", "0.00001")
            install_ideo = (*ideo_options, "--weights_root", ideo_installed.parent)
            for stage_name in ("text_packed_weights", "denoising_packed_weights", "vae_encoder_packed_weights",
                               "vae_decoder_packed_weights"):
                (ideo_source / stage_name).mkdir(parents=True)
                (ideo_source / stage_name / "w_BFP.bin").write_bytes(bytes(range(256)) * 2 + stage_name.encode())
            ideo_licenses = Path(__file__).resolve().parents[3] / "model_licenses" / ideo_id
            for name, original in (("LICENSE", "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"),
                                   ("LICENSE-FLUX.2-VAE", "LICENSE-FLUX.2-VAE"), ("Notice", "Notice")):
                shutil.copyfile(ideo_licenses / original, ideo_source / name)
            (ideo_source / "prepare_manifest.json").write_text(json.dumps({
                "id": ideo_id, "recipe": ideo_id, "recipe_version": 2,
                "source": "ideogram-ai/Ideogram-4.6-dev", "commit": "3293483fef40536b15b2edbb9696ecb870432493",
            }), encoding="utf-8")
            run(*pack_ideo, "--pack_dir", ideo_packed)
            repos[ideo_repo] = {p.name: p.read_bytes() for p in (ideo_packed / ideo_id).iterdir()}
            for answer in (None, "no\n"):
                before = len(requests)
                log = run(*install_ideo, expected=1, stdin_text=answer)
                assert "Ideogram Non-Commercial Model Agreement" in log and "US$1 million" in log, log
                assert f"https://huggingface.co/{ideo_repo}/blob/main/LICENSE)" in log and "not accepted" in log, log
                assert not any(path.endswith(".safetensors") for path, _ in requests[before:]), requests[before:]
                assert not ideo_installed.exists(), log
            run(*install_ideo, stdin_text="I agree\n")
            for original in ideo_source.rglob("*"):
                if original.is_file() and original.name != "prepare_manifest.json":
                    assert original.read_bytes() == (ideo_installed / original.relative_to(ideo_source)).read_bytes(), original
            log = run(*install_ideo)
            assert "up to date" in log and "type I agree" not in log, log

            # Installs made before the VAE was added have the same source commit but recipe version 1.
            manifest = json.loads((ideo_installed / "prepare_manifest.json").read_text())
            manifest["recipe_version"] = 1
            manifest["packed"]["blobs"] = {}
            (ideo_installed / "prepare_manifest.json").write_text(json.dumps(manifest))
            shutil.rmtree(ideo_installed / "vae_decoder_packed_weights")
            log = run(*install_ideo, "--accept_license")
            assert "accepted with --accept_license" in log, log
            assert (ideo_installed / "vae_decoder_packed_weights/w_BFP.bin").is_file(), log

            good_index = repos[ideo_repo]["model.safetensors.index.json"]
            for name in ("LICENSE", "LICENSE-FLUX.2-VAE", "Notice"):
                index = json.loads(good_index)
                del index["weight_map"][name]
                repos[ideo_repo]["model.safetensors.index.json"] = json.dumps(index).encode()
                log = run(*install_ideo, "--force", "--accept_license", expected=1)
                assert "packed index must include " + name + " " in log, log
                assert (ideo_installed / name).read_bytes() == (ideo_source / name).read_bytes()
                data = (ideo_source / name).read_bytes()
                (ideo_source / name).unlink()
                log = run(*pack_ideo, "--pack_dir", root / "invalid pack", expected=1)
                assert "missing or empty " + name in log, log
                (ideo_source / name).write_bytes(data)
            print("PASS: Ideogram catalog, license prompt, VAE upgrade, all three notices required", flush=True)

            # One run per weights root; the lock goes away with the process that held it.
            write_config([dict(tiny, packed_repo="fixture/blocked")])
            lock_root = root / "lock weights"
            first_process = subprocess.Popen([str(bindir / "prepare_base.exe"), "--weights_root", str(lock_root)],
                                             cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                assert entered.wait(10), "the first process did not reach the fixture API"
                message = run("--weights_root", lock_root, expected=2)
                assert "another prepare.exe or prepare_base.exe" in message, message
            finally:
                first_process.kill()
                release.set()
                first_process.communicate(timeout=10)
            write_config([])
            run("--weights_root", lock_root)
            print("PASS: one run per weights root, lock released when the process ends", flush=True)
    finally:
        release.set()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
