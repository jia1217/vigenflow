#!/usr/bin/env python3
"""Build the NPU programs of a model with Peano and assemble a runnable pack.

designs.py lists the arrays and the models. Each one becomes an .xclbin (the program) and one instruction
file per shape. Every instruction file must match release/<model>.sha256 byte for byte. The
release built most kernels with another compiler, so their core code differs, but the images
are identical. After changing a kernel, compare images on the NPU.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from designs import DESIGNS, MODELS
from instructions import transaction

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INSTALLED = ROOT / 'models/all_npu_files'
OUTPUT = ROOT / 'build/npu'


def release(model):
    """Released file -> SHA-256, with paths relative to the pack."""
    prefix = f'models/all_npu_files/{model}/'
    lines = [line.split('  ', 1) for line in (HERE / f'release/{model}.sha256').read_text().splitlines()]
    return {name.removeprefix(prefix): digest for digest, name in lines}


def expected(name, path):
    """SHA-256 of an instruction file. Models that share a design use the same bytes."""
    digests = {release(model)[path] for model, designs in MODELS.items() if name in designs}
    if len(digests) != 1:
        raise ValueError(f'The models disagree about {path}')
    return digests.pop()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check():
    """Check the table without a compiler: every source exists and every released file has one."""
    for name, design in DESIGNS.items():
        for source in (design.array, design.kernel):
            if not (HERE / source).is_file():
                raise FileNotFoundError(f'{name}: {source}')
        compile((HERE / design.array).read_text(), design.array, 'exec')
    files = 0
    for model, names in MODELS.items():
        known = release(model)
        files += len(known)
        # Only FLUX.1's list has compiled programs. The other models build theirs differently from the release.
        programs = any(path.endswith('.xclbin') for path in known)
        provided = [path for name in names
                    for path in (*DESIGNS[name].insts, *(DESIGNS[name].xclbins if programs else ()))]
        if sorted(provided) != sorted(known):
            raise ValueError(f'designs.py and release/{model}.sha256 differ: {sorted(set(provided) ^ set(known))}')
    generated = 0
    for name, design in DESIGNS.items():
        for path in design.insts:
            data = transaction.generate(name, Path(path).stem)
            if data is None:
                continue
            if sha256(data) != expected(name, path):
                raise ValueError(f'Generated instructions differ from the release: {path}')
            generated += 1
    print(f'Checked {len(DESIGNS)} designs, {files} released files and {generated} generated instruction files')


def compile_kernel(design, work, env):
    source = HERE / design.kernel
    flags = ['-O2', '-std=c++20', '--target=aie2p-none-unknown-elf', '-Wno-parentheses', '-Wno-attributes',
             '-Wno-macro-redefined', '-DNDEBUG', '-D__AIE_API_AIE_ADF_HPP__',
             '-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16', f'-I{env["AIEOPT_DIR"]}/include', '-DBIT_WIDTH=8',
             *(['-fstack-size-section'] if design.stack_report else []), f'-I{HERE}/common', *design.flags]
    run([f'{env["PEANO_INSTALL_DIR"]}/bin/clang++', *flags, '-c', str(source), '-o', source.stem + '.o'],
        work, work / 'kernel.log', env)


def run(command, cwd, log, env):
    with log.open('w') as output:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text(errors='replace').replace('\r', '\n').splitlines()[-15:]
        raise RuntimeError(f'Command failed ({result.returncode}); {log}\n' + '\n'.join(tail))


def write_mlir(design, settings, target, env):
    """Run the array script. Settings are its one argument, or environment variables."""
    arguments = [settings] if isinstance(settings, str) else []
    if not arguments:
        env = env | {key: str(value) for key, value in settings.items()}
    with target.open('w') as stream:
        subprocess.run([sys.executable, HERE / design.array, *arguments], cwd=target.parent, env=env,
                       stdout=stream, check=True)


def build(name):
    """Compile one array and generate its instruction files."""
    print('Building', name, flush=True)
    design = DESIGNS[name]
    work = OUTPUT / 'work' / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1')
    compile_kernel(design, work, env)
    for i, (path, settings) in enumerate(design.insts.items()):
        stem = Path(path).stem
        write_mlir(design, settings, work / f'{stem}.mlir', env)
        command = ['aiecc', '-j', '4', '--alloc-scheme=' + design.allocation,
                   '--peano=' + env['PEANO_INSTALL_DIR'], '--get-npu-insts', f'--npu-insts-name={stem}.bin']
        if i == 0:  # all shapes of an array share its program
            command += ['--get-xclbin', '--xclbin-name=unchecked.xclbin']
        run([*command, f'{stem}.mlir'], work, work / f'{stem}.log', env)
        data = design.rewrite.get(path, bytes)((work / f'{stem}.bin').read_bytes())
        if sha256(data) != expected(name, path):
            raise ValueError(f'Instructions differ from the release: {name} {path}')
        target = work / 'files' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if design.peano_release:
        for installed in INSTALLED.glob(f'*/{design.xclbins[0]}'):
            if payload(work / 'unchecked.xclbin') != payload(installed):
                raise ValueError(f'The program differs from the installed one: {name}, {installed}')
    # Last, so that an interrupted build is never taken for a finished one.
    for path in design.xclbins:
        target = work / 'files' / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / 'unchecked.xclbin', target)


def payload(xclbin):
    """Hashes of the device images. The container's UUID changes with every build."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(['xclbinutil', '-i', str(xclbin), '--dump-section', f'AIE_PARTITION:JSON:{folder}/aie.json'],
                       check=True, stdout=subprocess.DEVNULL)
        hashes = sorted(partition_hash(path) for path in Path(folder).glob('*.pdi'))
        if not hashes:
            raise ValueError(f'Missing device image in {xclbin}')
        return hashes


def partition_hash(path):
    # AIE2P single-partition PDI. Image header attributes and its checksum
    # can vary with bootgen. Hash the full configuration data partition.
    data = path.read_bytes()
    header, count = struct.unpack_from('<II', data, 0x90)
    if data[0x38:0x3c] != b'IDPP' or count != 1 or header != 0x34:
        raise ValueError(f'Unexpected AIE partition layout in {path}')
    length = struct.unpack_from('<I', data, header * 4 + 8)[0]
    offset = struct.unpack_from('<I', data, header * 4 + 32)[0]
    if offset != 0x54 or length == 0 or (offset + length) * 4 != len(data):
        raise ValueError(f'Invalid configuration bounds in {path}')
    return sha256(data[offset * 4:])


def assemble(model):
    """Copy the finished arrays into one pack that run.exe can use."""
    names = MODELS[model]
    missing = [name for name in names
               if not all((OUTPUT / 'work' / name / 'files' / path).is_file()
                          for path in (*DESIGNS[name].insts, *DESIGNS[name].xclbins))]
    if missing:
        print(f'For a complete {model} pack, build these designs too:', *missing)
        return
    pack = OUTPUT / model
    shutil.rmtree(pack, ignore_errors=True)
    for name in names:
        shutil.copytree(OUTPUT / 'work' / name / 'files', pack, dirs_exist_ok=True)
    print(f'Wrote {sum(p.is_file() for p in pack.rglob("*"))} files to {pack}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('designs', nargs='*', help='Names from designs.py. Default: every design of the model')
    parser.add_argument('--model', default='flux1_schnell', choices=list(MODELS))
    parser.add_argument('--check', action='store_true', help='Check the table without a compiler')
    parser.add_argument('--jobs', type=int, default=2, help='Arrays to build at the same time')
    args = parser.parse_args()
    if set(args.designs) - set(DESIGNS) or args.jobs < 1:
        parser.error(f'Choose designs from {", ".join(DESIGNS)} and a positive job count')
    check()
    if args.check:
        return
    if not all(os.environ.get(v) for v in ('PEANO_INSTALL_DIR', 'AIEOPT_DIR')) or not shutil.which('aiecc'):
        parser.error('Activate MLIR-AIE and Peano first. See npu_designs/README.md.')
    names = args.designs or MODELS[args.model]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(build, names))
    assemble(args.model)


if __name__ == '__main__':
    main()
