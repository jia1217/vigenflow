#!/usr/bin/env python3
"""Exercise the real installer with fake Docker/curl; no downloads or host changes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

INSTALLER = Path(__file__).resolve().parents[1] / 'install.sh'
QWEN = 'qwen_image_2_1_turbo'
KREA = 'krea2_turbo'
FLUX3 = 'flux3_image_klein'
SEEDVR2 = 'seedvr2'
MOSS = 'moss_image_sft'
LTX = 'ltx_video_2B'
H3 = 'minimax_h3'
IDEOGRAM = 'ideogram_4_6_dev'
KANDINSKY = 'kandinsky_image_sr'
MING = 'ming_image_0_2'
WAN = 'wan2_2_5B'
H3_IMAGE = 'minimax_h3_image'
ALL = {'flux2_klein_4B', 'z_image_turbo', 'flux1_schnell', KREA, QWEN, FLUX3, SEEDVR2, MOSS, LTX, H3, IDEOGRAM, KANDINSKY,
       MING, WAN, H3_IMAGE}

FAKE_DOCKER = r'''
import json, os, pathlib, sys
args = sys.argv[1:]
root = pathlib.Path(os.environ['VGF_TEST_STATE'])
with (root / 'calls.jsonl').open('a') as log:
    log.write(json.dumps(args) + '\n')
state = root / 'installed.json'
installed = json.loads(state.read_text())
if args == ['--version']:
    print('Docker version test')
elif args == ['context', 'show']:
    print('default')
elif args[:2] == ['container', 'inspect']:
    sys.exit(0 if (root / 'old_webui').exists() else 1)
elif args and args[0] == 'run' and 'prepare' in args:
    options = args[args.index('prepare') + 1:]
    assert options[0] == '--only', options
    model = options[1]
    if model not in installed:
        licensed = ('qwen_image_2_1_turbo', 'krea2_turbo', 'flux3_image_klein',
                    'ltx_video_2B', 'minimax_h3', 'minimax_h3_image', 'ideogram_4_6_dev')
        if model in licensed and '--accept_license' not in options:
            sys.exit(1)  # no terminal to accept this model's terms
        installed.append(model)
        state.write_text(json.dumps(installed))
elif args and args[0] == 'run' and 'ls' in args:
    print('\n'.join(installed))
elif args and args[0] == 'run' and '-d' in args:
    print('fake-container')
'''


class InstallerTest(unittest.TestCase):
    def run_installer(self, models=None, *, krea=False, qwen=False, flux3=False, ltx=False, h3=False,
                      h3_image=False, ideogram=False, installed=(), old_webui=False, extra_env=None):
        with tempfile.TemporaryDirectory(prefix='vgf-installer-test-') as tmp:
            root = Path(tmp)
            bindir = root / 'bin'
            bindir.mkdir()
            (root / 'installed.json').write_text(json.dumps(list(installed)))
            if old_webui:
                (root / 'old_webui').touch()
            docker = bindir / 'docker'
            docker.write_text(f'#!{sys.executable}\n' + FAKE_DOCKER)
            docker.chmod(0o755)
            for name, body in [('curl', 'exit 0'), ('sudo', 'exit 99')]:
                executable = bindir / name
                executable.write_text('#!/bin/sh\n' + body + '\n')
                executable.chmod(0o755)
            # Simulate the device on CI. All other file tests use Bash's real builtin.
            startup = root / 'bash_env'
            startup.write_text("function [ {\n"
                               "  if [[ \"$*\" == '! -e /dev/accel/accel0 ]' ]]; then return 1; fi\n"
                               "  builtin [ \"$@\"\n}\n")
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith('VIGENFLOW_')}
            env.update(PATH=str(bindir) + ':' + os.defpath, BASH_ENV=str(startup),
                       VGF_TEST_STATE=str(root),
                       VIGENFLOW_IMAGE='vigenflow:test',
                       VIGENFLOW_ACCEPT_KREA_LICENSE='yes' if krea else 'no',
                       VIGENFLOW_ACCEPT_QWEN_LICENSE='yes' if qwen else 'no',
                       VIGENFLOW_ACCEPT_FLUX3_LICENSE='yes' if flux3 else 'no',
                       VIGENFLOW_ACCEPT_LTX_LICENSE='yes' if ltx else 'no',
                       VIGENFLOW_ACCEPT_MINIMAX_H3_LICENSE='yes' if h3 else 'no',
                       VIGENFLOW_ACCEPT_MINIMAX_H3_IMAGE_LICENSE='yes' if h3_image else 'no',
                       VIGENFLOW_ACCEPT_IDEOGRAM_LICENSE='yes' if ideogram else 'no')
            env.pop('CIVITAI_TOKEN', None)
            env.pop('HF_TOKEN', None)
            if models is not None:
                env['VIGENFLOW_MODELS'] = models
            env.update(extra_env or {})
            result = subprocess.run(['bash', str(INSTALLER)], cwd=root, env=env,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                    start_new_session=True, timeout=20)
            log = root / 'calls.jsonl'
            calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            prepares = [c[c.index('prepare') + 1:] for c in calls if c[0] == 'run' and 'prepare' in c]
            starts = [c[c.index('serve') + 1:] for c in calls if c[0] == 'run' and 'serve' in c]
            return result, calls, prepares, starts

    def test_qwen_only_uses_shared_weights_and_correct_default(self):
        result, _, prepares, starts = self.run_installer(QWEN, qwen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', QWEN, '--accept_license']])
        self.assertEqual(starts, [['--model', 'qwen-image-2.1-turbo']])

    def test_all_selects_every_model_once(self):
        result, _, prepares, starts = self.run_installer(
            'all', krea=True, qwen=True, flux3=True, ltx=True, h3=True, h3_image=True, ideogram=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual({args[1] for args in prepares}, ALL)
        self.assertEqual(len(prepares), len(ALL))
        order = [args[1] for args in prepares]
        self.assertLess(order.index(H3), order.index(H3_IMAGE))  # H3's encoders are reused
        self.assertEqual({args[1] for args in prepares if '--accept_license' in args},
                         {KREA, QWEN, FLUX3, LTX, H3, H3_IMAGE, IDEOGRAM})
        self.assertEqual(starts, [['--model', 'z-image-turbo']])

    def test_krea_acceptance_does_not_accept_qwen(self):
        result, _, prepares, starts = self.run_installer('all', krea=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(['--only', KREA, '--accept_license'], prepares)
        self.assertIn(['--only', QWEN], prepares)
        self.assertIn('Some models were not downloaded', result.stdout)
        self.assertEqual(starts, [['--model', 'z-image-turbo']])

    def test_qwen_acceptance_does_not_accept_krea(self):
        result, _, prepares, starts = self.run_installer(KREA + ',' + QWEN, qwen=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(['--only', KREA], prepares)
        self.assertIn(['--only', QWEN, '--accept_license'], prepares)
        self.assertEqual(starts, [['--model', 'qwen-image-2.1-turbo']])

    def test_qwen_without_acceptance_does_not_start_an_empty_install(self):
        result, _, prepares, starts = self.run_installer(QWEN)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', QWEN]])
        self.assertEqual(starts, [])
        self.assertIn('No model weights were downloaded', result.stderr)

    def test_existing_qwen_can_be_reused_without_another_acceptance(self):
        result, _, _, starts = self.run_installer(QWEN, installed=[QWEN])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(starts, [['--model', 'qwen-image-2.1-turbo']])

    def test_default_selection_still_installs_flux2(self):
        result, _, prepares, starts = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', 'flux2_klein_4B']])
        self.assertEqual(starts, [['--model', 'flux2-klein-4B']])

    def test_flux3_needs_its_own_acceptance_and_starts_its_model(self):
        result, _, prepares, starts = self.run_installer(FLUX3, krea=True, qwen=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', FLUX3]])
        self.assertEqual(starts, [])
        result, _, prepares, starts = self.run_installer(FLUX3, flux3=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', FLUX3, '--accept_license']])
        self.assertEqual(starts, [['--model', 'flux3-image-klein']])

    def test_moss_needs_no_acceptance_and_starts_its_model(self):
        result, _, prepares, starts = self.run_installer(SEEDVR2 + ',' + MOSS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', SEEDVR2], ['--only', MOSS]])
        self.assertEqual(starts, [['--model', 'moss-image-sft']])

    def test_ltx_is_not_the_default_beside_an_image_model(self):
        result, _, prepares, starts = self.run_installer(LTX + ',' + MOSS, ltx=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', LTX, '--accept_license'], ['--only', MOSS]])
        self.assertEqual(starts, [['--model', 'moss-image-sft']])

    def test_ltx_needs_its_own_acceptance_and_alone_starts_the_video_model(self):
        result, _, prepares, starts = self.run_installer(LTX, krea=True, qwen=True, flux3=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', LTX]])
        self.assertEqual(starts, [])
        result, _, prepares, starts = self.run_installer(LTX, ltx=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', LTX, '--accept_license']])
        self.assertEqual(starts, [['--model', 'ltx-video-2B']])

    def test_minimax_h3_needs_its_own_acceptance_and_alone_starts_the_video_model(self):
        result, _, prepares, starts = self.run_installer(H3, krea=True, qwen=True, flux3=True, ltx=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', H3]])
        self.assertEqual(starts, [])
        result, _, prepares, starts = self.run_installer(H3, h3=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', H3, '--accept_license']])
        self.assertEqual(starts, [['--model', 'minimax-h3']])

    def test_minimax_h3_is_not_the_default_beside_an_image_model(self):
        result, _, prepares, starts = self.run_installer(H3 + ',' + LTX + ',' + MOSS, ltx=True, h3=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', H3, '--accept_license'], ['--only', LTX, '--accept_license'],
                                    ['--only', MOSS]])
        self.assertEqual(starts, [['--model', 'moss-image-sft']])

    def test_minimax_h3_image_needs_its_own_acceptance_and_starts_as_an_image_model(self):
        result, _, prepares, starts = self.run_installer(H3_IMAGE, h3=True, ideogram=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', H3_IMAGE]])
        self.assertEqual(starts, [])
        result, _, prepares, starts = self.run_installer(H3 + ',' + H3_IMAGE, h3_image=True, installed=[H3])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', H3], ['--only', H3_IMAGE, '--accept_license']])
        self.assertEqual(starts, [['--model', 'minimax-h3-image']])

    def test_ideogram_needs_its_own_acceptance(self):
        result, _, prepares, starts = self.run_installer(
            IDEOGRAM, krea=True, qwen=True, flux3=True, ltx=True, h3=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(prepares, [['--only', IDEOGRAM]])
        self.assertEqual(starts, [])

    def test_ideogram_is_an_image_default_and_does_not_accept_qwen(self):
        result, _, prepares, starts = self.run_installer(
            QWEN + ',' + IDEOGRAM, ideogram=True, installed=[H3, SEEDVR2])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', QWEN], ['--only', IDEOGRAM, '--accept_license']])
        self.assertEqual(starts, [['--model', 'ideogram-4.6-dev']])

    def test_existing_ideogram_weights_are_reused(self):
        result, _, prepares, starts = self.run_installer(IDEOGRAM, installed=[IDEOGRAM])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', IDEOGRAM]])
        self.assertEqual(starts, [['--model', 'ideogram-4.6-dev']])

    def test_seedvr2_alone_starts_the_upscaler(self):
        result, _, prepares, starts = self.run_installer(SEEDVR2)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', SEEDVR2]])
        self.assertEqual(starts, [['--model', 'seedvr2-3B']])

    def test_seedvr2_is_not_the_default_beside_an_image_model(self):
        result, _, _, starts = self.run_installer(SEEDVR2 + ',' + KREA, krea=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(starts, [['--model', 'krea2-turbo']])

    def test_kandinsky_alone_starts_the_upscaler(self):
        result, _, prepares, starts = self.run_installer(KANDINSKY)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', KANDINSKY]])
        self.assertEqual(starts, [['--model', 'kandinsky-imagesr-2.0']])

    def test_kandinsky_is_not_the_default_beside_an_image_model(self):
        result, _, _, starts = self.run_installer(KANDINSKY + ',' + MOSS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(starts, [['--model', 'moss-image-sft']])

    def test_ming_starts_as_an_image_model(self):
        result, _, prepares, starts = self.run_installer(MING)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', MING]])
        self.assertEqual(starts, [['--model', 'ming-image-0.2']])

    def test_wan_alone_starts_the_video_model(self):
        result, _, prepares, starts = self.run_installer(WAN)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(prepares, [['--only', WAN]])
        self.assertEqual(starts, [['--model', 'wan2.2-5B']])

    def test_wan_is_not_the_default_beside_an_image_model(self):
        result, _, _, starts = self.run_installer(WAN + ',' + MOSS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(starts, [['--model', 'moss-image-sft']])

    def test_invalid_weight_id_is_rejected_before_download(self):
        result, calls, prepares, starts = self.run_installer('qwen_image_2_1_turbo_edit')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Unknown model', result.stderr)
        self.assertFalse(any(c[0] == 'pull' for c in calls))
        self.assertEqual(prepares, [])
        self.assertEqual(starts, [])

    def test_only_the_built_in_ui_is_started(self):
        result, calls, _, starts = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(starts, [['--model', 'flux2-klein-4B']])
        self.assertEqual([c for c in calls if c[0] == 'run' and '-d' in c and 'serve' not in c], [])
        self.assertIn('http://localhost:11283/', result.stdout)
        self.assertNotIn('vigenflow-webui', result.stdout)

    def test_old_openwebui_is_left_alone_with_a_note(self):
        result, calls, _, _ = self.run_installer(old_webui=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(any('vigenflow-webui' in c and c[0] in ('rm', 'run', 'stop') for c in calls))
        self.assertIn('rm -f vigenflow-webui', result.stdout)

    def test_lora_tokens_reach_the_server_only_when_set(self):
        result, calls, _, _ = self.run_installer(extra_env={'CIVITAI_TOKEN': 'abc'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        server = [c for c in calls if c[0] == 'run' and 'serve' in c][0]
        self.assertIn('CIVITAI_TOKEN=abc', server)
        self.assertFalse(any(arg.startswith('HF_TOKEN') for arg in server))
        result, calls, _, _ = self.run_installer()
        server = [c for c in calls if c[0] == 'run' and 'serve' in c][0]
        self.assertFalse(any('TOKEN' in arg for arg in server))


if __name__ == '__main__':
    unittest.main()
