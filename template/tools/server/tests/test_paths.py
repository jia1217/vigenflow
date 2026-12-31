#!/usr/bin/env python3
"""Check how the server finds workers, weights and NPU programs, using empty fixture files."""
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]


def run(*args, status=0, contains=''):
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != status or contains not in result.stdout:
        raise AssertionError(f'{args} returned {result.returncode}\n{result.stdout}')


def check_server(work):
    src = ROOT / 'tools/server/src'
    root = work / 'server_fixture'
    exe = root / 'tools/server/vigenflow_ubuntu/vgf-serve'
    exe.parent.mkdir(parents=True)
    (root / 'lib/npu_programs/gemm').mkdir(parents=True)
    (root / 'models/model_template').mkdir(parents=True)
    models = root / 'models'
    weights = models / 'all_model_weights'
    for name in ('krea2_turbo', 'moss_image_sft', 'ideogram_4_6_dev', 'flux1_schnell',
                 'flux2_klein_4B', 'flux3_image_klein', 'flux3_image_klein_edit',
                 'qwen_image_2_1_turbo', 'qwen_image_2_1_turbo_edit', 'z_image_turbo', 'seedvr2_3B',
                 'ltx_video_2B', 'minimax_h3', 'kandinsky_image_sr'):
        worker = models / name / 'run.exe'
        worker.parent.mkdir()
        worker.write_text('keep_denoising preview_interval Stopped by request Image-to-video')
        if not name.endswith('_edit') and name not in ('ideogram_4_6_dev', 'ltx_video_2B'):
            (weights / ('seedvr2' if name == 'seedvr2_3B' else name)).mkdir(parents=True)
    (weights / 'flux2_klein_4B/vae_encoder_packed_weights').mkdir()
    # The installed (prepare_base) Kandinsky layout: packed BFP16 transformer and the BF16 VAE.
    for stage, files in (('transformer_bfp16', ('config.json', 'manifest.json', 'linear.bfp', 'other.safetensors')),
                         ('vae', ('config.json', 'diffusion_pytorch_model.safetensors'))):
        folder = weights / 'kandinsky_image_sr' / stage
        folder.mkdir()
        for filename in files:
            (folder / filename).write_bytes(b'{}' if filename.endswith('.json') else b'fixture')
    for filename in ('gemm/bfp16/reference.json', 'gemm/bfp16/insts/reference.bin',
                     'gemm/bfp16/xclbins/mm_bfp_new.xclbin', 'attention/head_dim_128/xclbins/attention.xclbin',
                     'attention/head_dim_128/insts/attention.bin'):
        path = root / 'lib/npu_programs' / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    for program in ('flux1_schnell', 'flux2_klein_4B/vae_encoder_runtime_files',
                    'flux3_image_klein/base', 'flux3_image_klein/edit', 'qwen_image_21/base',
                    'qwen_image_21/edit', 'z_image_turbo', 'seedvr2_3B', 'ltx_video_2B'):
        (models / 'all_npu_files' / program).mkdir(parents=True)
    for name, family in (('demo', 'krea2'), ('artist', 'moss')):
        (models / name).mkdir()
        (models / name / 'worker.json').write_text(json.dumps({'id': name + '-v1', 'family': family}))
        (models / name / 'run.exe').write_text('keep_denoising preview_interval Stopped by request')
        (weights / name).mkdir()
    (models / 'ltx_video_2B/weights').mkdir()
    (models / 'minimax_h3/npu').mkdir()
    (weights / 'minimax_h3/text_encoder').symlink_to(root / 'missing')
    (root / 'override_programs').mkdir()
    for stage in ('text_encoder', 'dit', 'vision', 'vae_encoder', 'vae_decoder', 'audio_decoder'):
        folder = root / 'override_weights' / stage
        folder.mkdir(parents=True)
        (folder / 'weights.bin').write_bytes(b'example')
    (root / 'override_weights/tokenizer.json').write_text('{}')
    run('g++-13', '-std=c++17', '-I', src, src.parent / 'tests/template_paths_test.cpp',
        src / 'server_config.cpp', src / 'cli.cpp', '-o', exe)
    run(exe)
    run(exe, '--model', 'moss-image-sft', '-w', root / 'override_weights', '-n', root / 'override_programs')
    (weights / 'ltx_video_2B').mkdir()
    run(exe, '--model', 'minimax-h3', '-w', root / 'override_weights', '-n', root / 'override_programs')
    # A native host + NPU install does not contain template source.
    (models / 'model_template').rmdir()
    run(exe)
    for invalid in ({'id':'..','family':'krea2'}, {'id':'demo-v1','family':'moss'}, {'id':'../bad','family':'moss'},
                    {'id':'artist-v1','family':'unknown'}, {'id':'krea2-turbo','family':'krea2'}):
        (models / 'artist/worker.json').write_text(json.dumps(invalid))
        run(exe, status=2, contains='worker.json')
    print('PASS all template model paths, edit pairs, LTX fallback, H3 readiness and CLI overrides')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='vgf-paths-') as folder:
        check_server(Path(folder))
