#!/usr/bin/env python3
"""Linux regression test for one-shot and persistent workers, image generation and video delivery.

Usage: tests/test_balanced_only.py [vgf-serve] [--ui]   (--ui also drives the page in headless Chrome)
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from PIL import Image

here = Path(__file__).resolve().parent
args = [a for a in sys.argv[1:] if a != '--ui']
binary = (Path(args[0]) if args else here.parent / 'vigenflow_ubuntu/vgf-serve').resolve()
with tempfile.TemporaryDirectory(prefix='vgf-balanced-test-') as tmp:
    root = Path(tmp) / 'package'  # weights are looked up beside it, in all_model_weights
    root.mkdir()
    folders = ['z_image_turbo', 'flux1_schnell', 'flux2_klein_4B', 'krea2_turbo',
               'qwen_image_2_1_turbo', 'moss_image_sft', 'flux2_klein_4B_edit', 'qwen_image_2_1_turbo_edit']
    worker_start = '''#!/usr/bin/env python3
import json, os, pathlib, sys, time
from PIL import Image
args = sys.argv[1:]
root = pathlib.Path.cwd().parent
with (root / 'launches.jsonl').open('a') as f:
    f.write(json.dumps({'pid': os.getpid(), 'model': pathlib.Path.cwd().name, 'args': args})+'\\n')
'''
    one_shot = '''if '--worker' in args or '--help' in args or '--mode' in args:
    sys.exit(2)
out = pathlib.Path(args[args.index('--output')+1])
seed = int(args[args.index('--seed')+1])
if '--input_image' in args:
    image = Image.open(args[args.index('--input_image')+1])
    image.load()
    assert image.size == (320, 192)  # both editors get the uploaded image as it is
if seed == -1:
    out.write_bytes(b'partial')
    sys.exit(7)
if seed == -3:
    time.sleep(1)
Image.new('RGB', (2, 2), (seed % 255, 40, 90)).save(out)
print('E2E runtime: 0.02 s')
'''
    def install_worker(folder, source):
        target = root / folder / 'run.exe'
        target.parent.mkdir()
        target.write_text(worker_start + source)
        target.chmod(0o755)

    for folder in folders:
        install_worker(folder, one_shot)

    # Only this fixture advertises the persistent protocol. The original eight stay one-shot.
    persistent = '''if '--worker' in args:
    assert '--keep_denoising' in args
    for line in sys.stdin:
        req = json.loads(line)
        Image.new('RGB', (2, 2), (req['seed'], 0, 0)).save(req['output'])
        print(json.dumps({'id': req['id'], 'ok': True}), flush=True)
    sys.exit(0)
'''
    install_worker('flux3_image_klein', persistent + one_shot)
    sample = root / 'sample.mp4'
    if '--ui' in sys.argv:
        subprocess.run(['ffmpeg', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=s=256x256:r=24',
                        '-frames:v', '9', '-c:v', 'libx264', str(sample)], check=True)
    else:
        sample.write_bytes(bytes.fromhex('0000001866747970') + b'isom')
    install_worker('ltx_video_2B', '''
# Image-to-video
assert '--steps' not in args
pathlib.Path(args[args.index('--output')+1]).write_bytes((root / 'sample.mp4').read_bytes())
''')
    install_worker('minimax_h3', '''
# image to video: the first frame
assert '--steps' not in args
pathlib.Path(args[args.index('--output')+1]).write_bytes((root / 'sample.mp4').read_bytes())
''')
    # A video worker that can stay loaded; the LTX one above is a build without the option.
    install_worker('wan2_2_5B', '''
# Image-to-video
if '--worker' in args:
    assert '--keep_denoising' in args and not {'--image', '--seed', '--output', '--steps'} & set(args), args
    import signal
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    for line in sys.stdin:
        req = json.loads(line)
        assert set(req) <= {'id', 'prompt', 'seed', 'steps', 'output', 'input_image'} and req['steps'] == 4, req
        with (root / 'requests.jsonl').open('a') as f:
            f.write(line)
        if req['prompt'] == 'Wait for Stop':
            signal.sigwait({signal.SIGUSR1})
            print(json.dumps({'id': req['id'], 'ok': False, 'cancelled': True, 'error': 'Stopped by request'}), flush=True)
            continue
        pathlib.Path(req['output']).write_bytes((root / 'sample.mp4').read_bytes())
        print(json.dumps({'id': req['id'], 'ok': True, 'e2e_seconds': 1.5}), flush=True)
    sys.exit(0)
assert '--steps' not in args
pathlib.Path(args[args.index('--output')+1]).write_bytes((root / 'sample.mp4').read_bytes())
''')
    (root / 'flux1_schnell/loras.jsonc').write_text(json.dumps({'loras': [
        {'name': 'a', 'file': 'a.safetensors'}, {'name': 'b', 'file': 'b.safetensors'}]}))
    # MOSS: step-distilled LoRAs carry their own step count; turbo4 is on by default.
    (root / 'moss_image_sft/loras.jsonc').write_text(json.dumps({'loras': [
        {'name': 'turbo4', 'file': 't.safetensors', 'steps': 4, 'enabled': True},
        {'name': 'dmd8', 'file': 'd.safetensors', 'steps': 8}, {'name': 'style', 'file': 's.safetensors'}]}))
    weights = Path(tmp) / 'all_model_weights'
    for folder in folders + ['flux3_image_klein', 'ltx_video_2B', 'minimax_h3', 'wan2_2_5B']:
        if not folder.endswith('_edit'):  # an edit model shares its partner's weights
            (weights / folder).mkdir(parents=True)
    server_dir = root / 'server_test'
    server_dir.mkdir()
    exe = server_dir / 'vgf-serve'
    exe.symlink_to(binary)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'

    rejected = subprocess.run([str(exe), '--model', 'flux1-schnell', '--flux1-mode', 'performance',
                               '-p', str(port)], capture_output=True, text=True, timeout=10)
    assert rejected.returncode != 0 and 'Unknown argument' in rejected.stdout + rejected.stderr, rejected
    help_text = subprocess.run([str(exe), '--help'], capture_output=True, text=True, timeout=10)
    help_text = (help_text.stdout + help_text.stderr).lower()
    assert '--flux1-mode' not in help_text and 'memory' not in help_text and 'performance' not in help_text
    assert 'ltx-video-2b' in help_text and 'minimax-h3' in help_text

    log_path = root / 'server.log'
    with log_path.open('w') as log:
        proc = subprocess.Popen([str(exe), '--model', 'flux1-schnell', '-p', str(port),
                                 '-o', str(root / 'images')], stdout=log, stderr=log)
        def launches():
            path = root / 'launches.jsonl'
            return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        def post(path, data, content_type='application/json'):
            request = Request(base + path, data, {'Content-Type': content_type})
            try:
                with urlopen(request, timeout=15) as response:
                    return response.status, dict(response.headers), response.read()
            except HTTPError as error:
                return error.code, dict(error.headers), error.read()
        def generate(seed=1, model='flux1-schnell', expected=200, **extra):
            data = {'model': model, 'prompt': 'a fox\nwith "quotes"', 'seed': seed, 'response_format': 'b64_json'}
            data.update(extra)
            if model.endswith('-edit'):
                data.setdefault('size', '256x256')
                image = io.BytesIO()
                Image.new('RGB', (320, 192), (seed % 255, 40, 90)).save(image, format='PNG')
                boundary = 'vgf-balanced-test'
                parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                         for key, value in data.items()]
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="input.png"\r\nContent-Type: image/png\r\n\r\n'.encode() + image.getvalue() + b'\r\n')
                parts.append(f'--{boundary}--\r\n'.encode())
                status, headers, body = post('/v1/images/edits', b''.join(parts), f'multipart/form-data; boundary={boundary}')
            else:
                status, headers, body = post('/v1/images/generations', json.dumps(data).encode())
            assert status == expected, (status, body.decode())
            assert not any(key.lower() == 'x-memory-mode' for key in headers), headers
            result = json.loads(body)
            if status == 200:
                assert 'Memory_mode' not in result['metadata'], result['metadata']
            return result
        def last_launch_is_one_shot(model_folder='flux1_schnell'):
            launch = launches()[-1]
            assert launch['model'] == model_folder, launch
            assert not {'--worker', '--mode', '--help'} & set(launch['args']), launch
            return launch
        try:
            for attempt in range(100):
                try:
                    models = json.load(urlopen(base + '/v1/models', timeout=1))['data']
                    break
                except (URLError, ConnectionError):
                    if proc.poll() is not None:
                        raise AssertionError(log_path.read_text())
                    time.sleep(0.05)
            else:
                raise AssertionError('Server did not start')
            assert len(models) == len(folders) + 4
            moss = next(m for m in models if m['id'] == 'moss-image-sft')
            assert moss['default_steps'] == 50 and moss['size_limits']['min'] == 256, moss
            assert [l.get('steps') for l in moss['loras']] == [4, 8, None], moss['loras']
            assert all(m['size_limits']['min'] == 16 for m in models if m is not moss and not m.get('video'))
            assert all('memory_modes' not in m and 'default_mode' not in m for m in models), models
            assert not launches(), 'Startup must not launch or probe any run.exe'

            page = urlopen(base + '/', timeout=5).read().decode()
            assert 'mode-field' not in page and 'Memory mode' not in page and 'params.mode' not in page
            assert 'video-sound' in page and 'startsFromImage' in page

            # Missing weights: name the install command, start no worker, and need no server restart.
            for model, folder in [('z-image-turbo', 'z_image_turbo'), ('flux2-klein-4B-edit', 'flux2_klein_4B'),
                                  ('wan2.2-5B', 'wan2_2_5B')]:
                (weights / folder).rmdir()
                if model == 'wan2.2-5B':
                    status, _, body = post('/v1/videos/generations', json.dumps(
                        {'model': model, 'prompt': 'a fox', 'size': '768x448', 'num_frames': 49}).encode())
                    assert status == 500, (status, body)
                    error = json.loads(body)['error']
                else:
                    error = generate(model=model, expected=500)['error']
                assert f'{model} are not installed' in error and str(weights / folder) in error, error
                assert f'prepare/prepare_base.exe --only {folder}`' in error, error
                assert not launches() and not list(root.glob('images/*')), model
                (weights / folder).mkdir()

            generate(); first = last_launch_is_one_shot()
            generate(seed=2); assert last_launch_is_one_shot()['pid'] != first['pid']
            for mode in ['performance', 'balanced', 'invalid']:
                generate(mode=mode); last_launch_is_one_shot()
            assert 'Ignoring request fields not supported by run.exe' in log_path.read_text()

            generate(size='512x512', loras=['a']); launch = last_launch_is_one_shot()
            assert launch['args'][launch['args'].index('--width')+1] == '512'
            assert launch['args'][launch['args'].index('--lora')+1] == 'a'
            generate(loras=[]); launch = last_launch_is_one_shot()
            assert launch['args'][launch['args'].index('--lora')+1] == 'none'

            generate(seed=-1, expected=500)
            assert not list((root / 'images').iterdir()), 'Failed image must be removed'

            for model in [m['id'] for m in models if not m.get('video') and not m.get('keep_denoising')]:
                count = len(launches())
                generate(model=model, mode='performance')
                generate(seed=2, model=model, mode='performance')
                assert len(launches()) == count + 2, model
                a, b = launches()[-2:]
                assert a['pid'] != b['pid'], model
                for launch in (a, b):
                    assert not {'--worker', '--mode', '--help'} & set(launch['args']), (model, launch)
            edit_inputs = [l['args'][l['args'].index('--input_image')+1] for l in launches() if '--input_image' in l['args']]
            assert len(edit_inputs) == 4 and len(set(edit_inputs)) == 4

            model = 'flux3-image-klein'
            assert next(m for m in models if m['id'] == model)['keep_denoising']
            count = len(launches())
            for seed in (40, 41):
                result = generate(model=model, seed=seed)
                with Image.open(io.BytesIO(base64.b64decode(result['data'][0]['b64_json']))) as image:
                    assert image.getpixel((0, 0))[0] == seed
            assert len(launches()) == count + 1 and '--worker' in launches()[-1]['args']
            generate(model=model, keep_denoising=False)
            last_launch_is_one_shot('flux3_image_klein')
            generate(keep_denoising=True, expected=400)

            video = next(m for m in models if m['id'] == 'ltx-video-2B')
            assert video['image_to_video'] and video['video_limits']['frame_step'] == 8
            assert video['video_limits']['time_hint'] == 'about a minute' and not video['video_limits']['audio_prompt']
            assert video['size_limits'] == {'min': 256, 'max': 1280, 'multiple': 32}
            payload = {'model': video['id'], 'prompt': 'Snow falling', 'seconds': 2,
                       'frame_rate': 24, 'size': '768x512', 'response_format': 'url'}
            def post_video(**extra):
                return post('/v1/videos/generations', json.dumps({**payload, **extra}).encode())
            status, _, body = post_video()
            assert status == 200, body
            result = json.loads(body)
            assert result['metadata']['11_Frames'] == 49 and result['metadata']['12_Frame_rate'] == 24
            with urlopen(result['data'][0]['url']) as mp4:
                assert mp4.headers.get_content_type() == 'video/mp4' and mp4.read()[4:8] == b'ftyp'
            args = last_launch_is_one_shot('ltx_video_2B')['args']
            for flag, value in [('--width', '768'), ('--height', '512'), ('--num_frames', '49'), ('--frame_rate', '24')]:
                assert args[args.index(flag) + 1] == value, args
            assert post_video(size='752x512')[0] == 400
            assert post_video(num_frames=49)[0] == 400
            del payload['seconds']
            assert post_video(num_frames=10)[0] == 400
            assert post_video(model='flux1-schnell')[0] == 400
            generate(model=video['id'], expected=400)
            frame = io.BytesIO()
            Image.new('RGB', (320, 180), (1, 2, 3)).save(frame, format='PNG')
            data_url = 'data:image/png;base64,' + base64.b64encode(frame.getvalue()).decode()
            status, _, body = post_video(image=data_url)
            assert status == 200, body
            image_arg = last_launch_is_one_shot('ltx_video_2B')['args']
            assert image_arg[image_arg.index('--image') + 1].endswith('.png')

            wan = next(m for m in models if m['id'] == 'wan2.2-5B')
            assert wan['image_to_video'] and 'center-cropped' in wan['video_limits']['image_fit']
            for extra in ({}, {'image': data_url}):
                status, _, body = post('/v1/videos/generations', json.dumps({
                    'model': wan['id'], 'prompt': 'A fox', 'num_frames': 49, 'size': '768x448', 'response_format': 'url',
                    'keep_denoising': False, **extra}).encode())
                assert status == 200, body
                assert ('--image' in last_launch_is_one_shot('wan2_2_5B')['args']) == bool(extra)
            # The size limits the length: the default length shrinks to fit, a requested one is refused.
            for size, length, frames in [('1152x800', {}, '117'), ('1120x800', {}, '121'), ('1152x800', {'seconds': 4.875}, '117'),
                                         ('1152x800', {'seconds': 5.04}, None), ('1152x800', {'num_frames': 121}, None)]:
                count = len(launches())
                status, _, body = post('/v1/videos/generations', json.dumps({
                    'model': wan['id'], 'prompt': 'A fox', 'size': size, 'response_format': 'url', 'keep_denoising': False, **length}).encode())
                assert status == (200 if frames else 400), (size, length, body)
                if frames:
                    launch = last_launch_is_one_shot('wan2_2_5B')['args']
                    assert launch[launch.index('--num_frames') + 1] == frames, launch
                else:
                    assert b'at most 117 frames (4.88 s) at 1152x800' in body and len(launches()) == count, body

            # Kept between videos (the default): the prompt, seed and start image change per request; the size and length restart it.
            assert wan['keep_denoising'] and not video.get('keep_denoising')
            assert post_video(keep_denoising=True)[0] == 400
            count = len(launches())
            def wan_video(**extra):
                status, _, body = post('/v1/videos/generations', json.dumps({
                    'model': wan['id'], 'prompt': 'A fox', 'num_frames': 49, 'size': '768x448', 'response_format': 'url', **extra}).encode())
                assert status == 200, body
                return json.loads((root / 'requests.jsonl').read_text().splitlines()[-1])
            assert 'input_image' not in wan_video(seed=5)
            request = wan_video(seed=6, prompt='A wolf', image=data_url)
            assert request['seed'] == 6 and request['prompt'] == 'A wolf' and request['input_image'][0].endswith('.png')
            assert 'input_image' not in wan_video()
            assert len(launches()) == count + 1 and '--worker' in launches()[-1]['args'], launches()[count:]
            # Stop: the request ends as cancelled and the same worker makes the next video. Workers without it do not offer it.
            assert wan['supports_cancel'] and not video.get('supports_cancel')
            with ThreadPoolExecutor(1) as pool:
                stopped = pool.submit(post, '/v1/videos/generations', json.dumps({
                    'model': wan['id'], 'prompt': 'Wait for Stop', 'num_frames': 49, 'size': '768x448'}).encode())
                for _ in range(100):
                    if post('/v1/cancel', b'')[0] == 200: break
                    time.sleep(0.05)
                status, _, body = stopped.result()
            assert status == 409 and json.loads(body)['cancelled'], (status, body)
            wan_video(); assert len(launches()) == count + 1
            wan_video(num_frames=53); assert len(launches()) == count + 2
            wan_video(num_frames=53, size='768x480'); assert len(launches()) == count + 3
            generate(); last_launch_is_one_shot()

            h3 = next(m for m in models if m['id'] == 'minimax-h3')
            assert h3['image_to_video'] and h3['video_limits']['audio_prompt'] and h3['video_limits']['round_up_frames']
            assert h3['video_limits']['frame_step'] == 17 and h3['video_limits']['frame_rates'] == [24]
            assert h3['video_limits']['time_hint'] == 'about 7 minutes'
            assert h3['size_limits'] == {'min': 256, 'max': 1024, 'multiple': 32}
            assert h3['supported_sizes'][0] == '1024x576'
            h3_body = {'model': 'minimax-h3', 'prompt': 'A fox', 'seconds': 5, 'frame_rate': 24,
                       'size': '1024x576', 'response_format': 'url'}
            def post_h3(**extra):
                return post('/v1/videos/generations', json.dumps({**h3_body, **extra}).encode())
            status, _, body = post_h3()
            assert status == 200, body
            assert json.loads(body)['metadata']['11_Frames'] == 124
            h3_args = last_launch_is_one_shot('minimax_h3')['args']
            assert h3_args[h3_args.index('--num_frames') + 1] == '124'
            assert h3_args[h3_args.index('--frame_rate') + 1] == '24'
            assert post_h3(frame_rate=30)[0] == 400
            assert post_h3(size='1280x768')[0] == 400
            long_clip = {**h3_body}
            del long_clip['seconds']
            assert post('/v1/videos/generations', json.dumps({**long_clip, 'num_frames': 345, 'size': '1024x1024'}).encode())[0] == 400
            assert post('/v1/videos/generations', json.dumps({**long_clip, 'num_frames': 345, 'size': '1024x576'}).encode())[0] == 200
            status, _, body = post_h3(image=data_url, size='auto')
            assert status == 200, body
            canvas = last_launch_is_one_shot('minimax_h3')['args']
            assert '--first_image' in canvas  # MiniMax-H3 takes its first frame as --first_image
            # 320x180 -> short edge 768, area cap 768x1344, then the largest side 1024.
            ratio = 320 / 180
            width, height = 768 * ratio, 768.0
            cap = 768 * 1344
            scale = (cap / (width * height)) ** 0.5
            width, height = width * scale, height * scale
            scale = 1024 / max(width, height)
            width, height = width * scale, height * scale
            def snap(side):
                return min(1024, max(256, round(side / 32) * 32))
            assert int(canvas[canvas.index('--width') + 1]) == snap(width)
            assert int(canvas[canvas.index('--height') + 1]) == snap(height)

            # MOSS: a selected distilled LoRA sets the steps unless the request gives them.
            def moss_steps(**extra):
                generate(model='moss-image-sft', **extra)
                args = last_launch_is_one_shot('moss_image_sft')['args']
                return int(args[args.index('--steps')+1]), args[args.index('--lora')+1]
            assert moss_steps() == (4, 'turbo4')
            assert moss_steps(loras=['dmd8']) == (8, 'dmd8')
            assert moss_steps(loras=['style']) == (50, 'style')
            assert moss_steps(loras=[]) == (50, 'none')
            assert moss_steps(loras=['turbo4'], steps=6) == (6, 'turbo4')
            refused = generate(model='moss-image-sft', loras=['turbo4', 'dmd8'], expected=400)
            assert 'cannot be combined' in refused['error'], refused
            refused = generate(model='moss-image-sft', size='240x512', expected=400)
            assert 'at least 256' in refused['error'], refused
            assert all(not Path(path).exists() for path in edit_inputs), 'Edit uploads must be cleaned up'

            status, headers, body = post('/v1/chat/completions', json.dumps({
                'model': 'flux1-schnell', 'mode': 'performance', 'seed': 5,
                'messages': [{'role': 'user', 'content': 'a red fox'}],
                'tools': [{'type': 'function', 'function': {'name': 'generate_image'}}]}).encode())
            assert status == 200, body
            reply = json.loads(body)
            assert '![Generated image](' in reply['choices'][0]['message']['content'], reply
            assert 'Memory_mode' not in reply['metadata'], reply['metadata']
            launch = last_launch_is_one_shot()
            assert launch['args'][launch['args'].index('--seed')+1] == '5'

            # The client leaves before the image is ready; the server must survive writing the reply.
            count = len(launches())
            request = json.dumps({'model': 'flux1-schnell', 'prompt': 'slow', 'seed': -3}).encode()
            with socket.create_connection(('127.0.0.1', port)) as raw:
                raw.sendall(b'POST /v1/images/generations HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n'
                            + f'Content-Length: {len(request)}\r\n\r\n'.encode() + request)
                time.sleep(0.3)
            time.sleep(1.5)
            assert proc.poll() is None, log_path.read_text()
            generate(seed=6)
            assert len(launches()) == count + 2

            if '--ui' in sys.argv:
                profile = root / 'chrome-profile'
                shot = root / 'ui_balanced_only.png'
                subprocess.run(['node', str(here / 'ui_balanced_test.js'), base + '/', str(profile), str(shot)],
                               check=True, timeout=120)
                last_launch_is_one_shot()
            assert proc.poll() is None, log_path.read_text()
            print('PASS: balanced-only: no mode fields or flag, legacy workers one-shot without --mode '
                  '(API, edits, chat' + (', web UI' if '--ui' in sys.argv else '') + '), '
                  'persistent reuse and opt-out, video routing and MP4 delivery, size/LoRA args, failed-image and upload cleanup, client disconnect')
        finally:
            proc.terminate()
            proc.wait(timeout=10)
