"""Check that the source files are portable and that local links in the guides work."""
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'build', 'dist', 'tokenizers-cpp', '__pycache__', 'all_model_weights', 'all_npu_files', 'images',
        'vigenflow_ubuntu', '.git'}


def sources():
    """Tracked and new files in a Git checkout, or every source file in a plain copy."""
    try:
        listed = subprocess.run(['git', 'ls-files', '-co', '--exclude-standard'], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    paths = [ROOT / name for name in listed] or [
        p for p in ROOT.rglob('*') if not SKIP & set(p.relative_to(ROOT).parts) and p.suffix != '.exe']
    return {p for p in paths if p.is_file() or p.is_symlink()}


def main():
    paths = sources()
    folders = {parent for path in paths for parent in path.parents}
    errors = []
    for path in sorted(paths):
        name = path.relative_to(ROOT)
        if path.resolve() != path or path.suffix in {'.o', '.bin', '.exe', '.so', '.xclbin', '.safetensors'}:
            errors.append(f'{name} is not a regular source file')
            continue
        text = path.read_text(encoding='utf-8')
        if '\0' in text or re.search(r'/(?:home|Users)/[\w.-]+/|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----', text):
            errors.append(f'{name} contains binary data, a home path or a private key marker')
        if path.suffix != '.md':
            continue
        for link in re.findall(r'\]\(([^\s)]+)\)', text):
            parsed = urlsplit(link)
            if parsed.scheme or not parsed.path:
                continue
            target = (path.parent / unquote(parsed.path)).resolve()
            if target not in paths and target not in folders:
                errors.append(f'{name} has a missing local link to {link}')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS {len(paths)} portable sources and their local links')


if __name__ == '__main__':
    main()
