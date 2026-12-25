"""Isolated D8 candidate profile, mapped native-library checks and attempt logs."""
import argparse
import base64
import hashlib
from importlib import import_module
import importlib.metadata as metadata
import json
import os
import platform
import re
import shutil
import site
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

LOCK = Path(__file__).resolve().parents[1] / 'config/d8-linux-cu126.lock'
PYTHON = '3.12.16'
PYTHON_ARCHIVE_SHA = '482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad'
DRIVER_FLOOR = (560, 28, 3)
SCRATCH_FLOOR = 8 * 1024**3
CUDA_LIBRARY = re.compile(r'^lib(?:cudnn\w*|cublas\w*|cudart|nvrtc[\w-]*|cupti\w*|'
                          r'cufft\w*|curand\w*|cusolver\w*|cusparse\w*|nccl|nvJitLink|'
                          r'cufile\w*|nvToolsExt)\.so(?:\.|$)')
REQUIRED_LIBRARIES = ('libcudnn.so', 'libcublas.so', 'libcudart.so')
APPLICATION_MODULES = ('d8b_train', 'd8b_eval', 'd6b_bundle', 'd6b_relay', 'satlaspretrain_models')
COLAB_DRIVER_DIR = Path('/usr/lib64-nvidia')
COLAB_DRIVER_SEARCH = Path('/content/ouem-d8c-nvidia-driver')
DRIVER_LIBRARY = re.compile(
    r'(?P<family>libcuda|libcudadebugger|libnvidia-(?:ml|ptxjitcompiler|gpucomp|nvvm|nvvm70))'
    r'\.so(?:\.[0-9]+)*$'
)
CORE_DRIVERS = ('libcuda', 'libnvidia-ml')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, result):
    with path.open('x', encoding='utf-8') as output:
        json.dump(result, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')


def locked_versions():
    from packaging.utils import canonicalize_name, parse_wheel_filename

    versions = {}
    for line in LOCK.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#'):
            continue
        name, _, url, pin = line.split()
        wheel, version, _, _ = parse_wheel_filename(unquote(Path(urlparse(url).path).name))
        require(wheel == canonicalize_name(name) == name and name not in versions
                and re.fullmatch('--hash=sha256:[0-9a-f]{64}', pin), 'Invalid D8 wheel lock')
        versions[name] = str(version)
    return versions


def driver_link_target(path):
    target = path.readlink()
    if not target.is_absolute():
        target = path.parent / target
    family = DRIVER_LIBRARY.fullmatch(path.name)['family']
    match = DRIVER_LIBRARY.fullmatch(target.name)
    require(target.parent == path.parent and match and match['family'] == family,
            f'Unsafe driver library link: {path}')
    return target


def require_trusted_path(path):
    if sys.platform == 'linux':
        info = path.stat()
        require(info.st_uid == 0 and not info.st_mode & 0o022, f'Untrusted NVIDIA driver path: {path}')


def provider_driver_sources():
    root = COLAB_DRIVER_DIR
    require(root.is_dir() and root.resolve(strict=True) == root, 'Unsafe provider driver directory')
    require_trusted_path(root)
    aliases = {}
    for entry in sorted(root.iterdir()):
        require(not CUDA_LIBRARY.match(entry.name), f'Unexpected CUDA toolkit library at provider: {entry}')
        if not DRIVER_LIBRARY.fullmatch(entry.name):
            continue
        if entry.is_symlink():
            driver_link_target(entry)
        resolved = entry.resolve(strict=True)
        require(resolved.parent == root and resolved.is_file(), f'Unsafe provider driver library: {entry}')
        require_trusted_path(resolved)
        aliases[entry.name] = resolved
    require(all(f'{name}.so.1' in aliases for name in CORE_DRIVERS), 'Provider driver sonames missing')
    return aliases


def provider_driver_aliases(environ):
    """An empty search path uses the original isolated profile."""
    search = environ.get('LD_LIBRARY_PATH', '')
    if not search:
        return {}
    directory = COLAB_DRIVER_SEARCH
    require(search == str(directory), 'Unexpected NVIDIA driver library search path')
    require(directory.is_dir() and directory.resolve(strict=True) == directory, 'Unsafe driver search directory')
    require_trusted_path(directory)
    expected = provider_driver_sources()
    entries = {entry.name: entry for entry in directory.iterdir()}
    require(entries.keys() == expected.keys(), 'Unexpected NVIDIA driver search inventory')
    for name, entry in entries.items():
        require(entry.is_symlink() and entry.readlink() == expected[name],
                f'Unsafe NVIDIA driver search link: {entry}')
    return expected


def colab_driver_environment(environ):
    """Publish a fresh driver-only search directory in disposable Colab scratch."""
    require(environ.get('LD_LIBRARY_PATH', '') in ('', str(COLAB_DRIVER_DIR)),
            'Unexpected inherited NVIDIA driver library search path')
    sources = provider_driver_sources()
    directory = COLAB_DRIVER_SEARCH
    require(directory.parent.resolve(strict=True) == directory.parent, 'Unsafe driver search parent')
    directory.mkdir(mode=0o700)
    for name, target in sources.items():
        (directory / name).symlink_to(target)
    clean = {key: value for key, value in environ.items() if key not in ('PYTHONPATH', 'LD_PRELOAD')}
    clean['LD_LIBRARY_PATH'] = str(directory)
    provider_driver_aliases(clean)
    return clean


def loaded_paths(text, pattern=CUDA_LIBRARY):
    paths = set()
    for line in text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[-1].startswith('/'):
            continue
        name = Path(fields[-1].removesuffix(' (deleted)'))
        if pattern.match(name.name):
            require(not fields[-1].endswith(' (deleted)'), f'Deleted mapped library {name}')
            paths.add(name.resolve())
    return paths


def library_record(maps, distributions):
    """Verify loaded CUDA user libraries by actual path and owning wheel RECORD."""
    paths = loaded_paths(maps)
    for prefix in REQUIRED_LIBRARIES:
        require(sum(p.name == prefix or p.name.startswith(prefix + '.') for p in paths) == 1,
                f'Missing or mixed loaded CUDA family: {prefix}')
    owners = {}
    for dist in distributions:
        for entry in dist.files or ():
            if CUDA_LIBRARY.match(entry.name):
                path = Path(dist.locate_file(entry)).resolve()
                owners.setdefault(path, []).append((dist.metadata['Name'], entry))
    actual = {}
    for path in sorted(paths):
        hits = owners.get(path, [])
        require(len(hits) == 1, f'Mapped library has ambiguous or missing wheel owner: {path}')
        owner, entry = hits[0]
        require(owner.startswith('nvidia-') and owner.endswith('-cu12')
                and entry.hash is not None and entry.hash.mode == 'sha256',
                f'Unexpected CUDA package for {path}: {owner}')
        digest = sha256(path)
        record_hash = base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip('=')
        require(record_hash == entry.hash.value, f'Mapped library RECORD SHA mismatch: {path}')
        key = f'{owner}:{entry.as_posix()}'
        require(key not in actual, f'Duplicate mapped CUDA library: {key}')
        actual[key] = dict(path=str(path), sha256=digest)
    require(len({p.name for p in paths}) == len(paths), 'Multiple mapped copies of a CUDA library')
    return actual


def current_libraries():
    return library_record(Path('/proc/self/maps').read_text(), metadata.distributions())


def provider_driver_mappings(driver, aliases, maps):
    for name in CORE_DRIVERS:
        path = aliases[f'{name}.so.1']
        require(path.name == f'{name}.so.{driver}', f'Provider {name} does not match driver version {driver}')
    paths = set(aliases.values())
    mapped = loaded_paths(maps, DRIVER_LIBRARY)
    require(mapped <= paths and all(aliases[f'{name}.so.1'] in mapped for name in CORE_DRIVERS),
            'Missing or competing mapped provider driver library')
    require(len({DRIVER_LIBRARY.fullmatch(p.name)['family'] for p in mapped}) == len(mapped),
            'Mixed mapped provider driver library versions')
    return mapped


def provider_driver_record(driver, aliases, maps):
    mapped = provider_driver_mappings(driver, aliases, maps)
    identity = dict(search_path=str(COLAB_DRIVER_SEARCH), provider_path=str(COLAB_DRIVER_DIR),
                    aliases={name: str(path) for name, path in aliases.items()},
                    sha256={str(path): sha256(path) for path in sorted(set(aliases.values()))})
    return dict(identity=identity, mapped_paths=list(map(str, sorted(mapped))))


def current_provider_driver(driver):
    aliases = provider_driver_aliases(os.environ)
    require(bool(aliases), 'Expected validated provider driver path')
    return provider_driver_record(driver, aliases, Path('/proc/self/maps').read_text())


def check_application_imports():
    """Import the actual entry point and runtime helpers without running them."""
    for module in APPLICATION_MODULES:
        print(f'D8 application import check: {module}', flush=True)
        import_module(module)
    return list(APPLICATION_MODULES)


def live_profile(runtime_id, scratch):
    """Run only in a separately authorized GPU session."""
    require(sys.platform == 'linux' and platform.machine() == 'x86_64'
            and platform.python_implementation() == 'CPython' and platform.python_version() == PYTHON,
            'D8 CPython/platform mismatch')
    require(sys.prefix != sys.base_prefix and site.ENABLE_USER_SITE is False
            and re.search(r'^include-system-site-packages\s*=\s*false\s*$',
                          (Path(sys.prefix) / 'pyvenv.cfg').read_text(), re.M | re.I)
            and not any(os.environ.get(name) for name in ('PYTHONPATH', 'LD_PRELOAD')),
            'D8 requires an isolated venv without library overrides')
    driver_aliases = provider_driver_aliases(os.environ)
    if driver_aliases:
        print(f'D8 validated driver search: {COLAB_DRIVER_SEARCH}', flush=True)
    require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}', runtime_id), 'D8 runtime ID required')
    libc, version = platform.libc_ver()
    require(libc == 'glibc' and tuple(map(int, version.split('.'))) >= (2, 28), 'D8 glibc floor')
    require(shutil.disk_usage(scratch).free >= SCRATCH_FLOOR, 'D8 needs 8 GiB free scratch')
    subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)
    from packaging.utils import canonicalize_name

    packages = list(metadata.distributions())
    observed = {canonicalize_name(p.metadata['Name']): p.version for p in packages}
    require(observed == locked_versions() and len(observed) == len(packages), 'D8 installed wheel versions')
    application_imports = check_application_imports()
    try:
        driver_info = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
            text=True, stderr=subprocess.STDOUT).splitlines()
    except subprocess.CalledProcessError as exc:
        print((exc.output or '')[-4000:], flush=True)
        raise
    require(len(driver_info) == 1, 'D8 one GPU required')
    driver, name = [part.strip() for part in driver_info[0].split(',', 1)]
    require(tuple(map(int, driver.split('.'))) >= DRIVER_FLOOR and name in ('Tesla T4', 'NVIDIA T4'),
            'D8 T4 or driver mismatch')
    if driver_aliases:
        from ctypes import CDLL

        # Inspect both driver mappings before the first CUDA operation.
        _driver_handles = [CDLL(f'{library}.so.1') for library in CORE_DRIVERS]
        provider_driver_mappings(driver, driver_aliases, Path('/proc/self/maps').read_text())

    import numpy
    import PIL
    import pyproj
    import rasterio
    import torch
    import torchvision

    require(torch.__version__ == '2.7.1+cu126' and torchvision.__version__ == '0.22.1+cu126'
            and numpy.__version__ == '1.26.4' and PIL.__version__ == '11.3.0'
            and torch.version.cuda == '12.6' and torch.cuda.device_count() == 1
            and torch.cuda.get_device_capability(0) == (7, 5)
            and torch.backends.cudnn.version() == 90501, 'D8 loaded CUDA or Python package versions')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    x = torch.randn((1, 3, 32, 32), device='cuda', dtype=torch.float32, requires_grad=True)
    kernel = torch.randn((4, 3, 3, 3), device='cuda', dtype=torch.float32, requires_grad=True)
    loss = torch.nn.functional.conv2d(x, kernel).square().mean()
    loss.backward()
    require(all(torch.isfinite(t).all().item() for t in (loss, x.grad, kernel.grad)), 'D8 tiny FP32 CUDA probe')
    libraries = current_libraries()
    software = dict(python=PYTHON, python_executable_sha256=sha256(Path(sys._base_executable).resolve()),
                    python_archive_sha256=PYTHON_ARCHIVE_SHA, wheel_lock_sha256=sha256(LOCK),
                    glibc=version, driver=driver, packages=observed, cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), device='T4',
                    vram=torch.cuda.get_device_properties(0).total_memory,
                    gdal=rasterio.__gdal_version__, rasterio_proj=rasterio.__proj_version__,
                    pyproj=pyproj.proj_version_str,
                    mapped_libraries={key: value['sha256'] for key, value in libraries.items()})
    result = dict(runtime_id=runtime_id, software=software, mapped_libraries=libraries,
                  application_imports=application_imports,
                  boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                  scratch_free_bytes=shutil.disk_usage(scratch).free)
    if driver_aliases:
        record = current_provider_driver(driver)
        software['provider_driver'] = record['identity']
        result['mapped_driver_libraries'] = record['mapped_paths']
    return result


def run_logged(command, attempt, phase, limit=1024**2, *, env=None):
    """Reuse #129's head/tail subprocess capture, retaining late stderr and traceback."""
    attempt.mkdir()
    code = None
    try:
        with (attempt / 'child.log').open('xb') as out:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as child:
                head_left, overflow = limit, 0
                tail = bytearray()
                for chunk in iter(lambda: child.stdout.read1(65536), b''):
                    head = chunk[:head_left]
                    out.write(head)
                    head_left -= len(head)
                    tail.extend(chunk[len(head):])
                    overflow += len(chunk) - len(head)
                    if len(tail) > limit:
                        del tail[:-limit]
                if overflow > len(tail):
                    out.write(b'\n[intermediate output omitted]\n')
                out.write(tail)
                code = child.wait()
    except Exception as exc:
        write_json(attempt / 'result.json', dict(phase=phase, return_code=code,
                   status='FAILED', error=str(exc)[:4096]))
        raise
    write_json(attempt / 'result.json', dict(phase=phase, return_code=code,
               status='PASS' if code == 0 else 'FAILED'))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('probe', 'probe-child', 'trainer-attempt'))
    parser.add_argument('--approved-gpu', action='store_true')
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--runtime-id')
    parser.add_argument('--attempt', type=Path, required=True)
    args, trainer_args = parser.parse_known_args()
    require(args.approved_gpu, 'This phase requires separate owner GPU authorization')
    require(not any(os.environ.get(name) for name in ('PYTHONPATH', 'LD_PRELOAD')),
            'D8 requires an isolated child environment')
    provider_driver_aliases(os.environ)
    if args.mode == 'trainer-attempt':
        require(trainer_args and trainer_args[0] == '--', 'Provide D8 trainer arguments following --')
        command = [sys.executable, '-B', '-u', str(Path(__file__).with_name('d8b_train.py')), *trainer_args[1:]]
        raise SystemExit(run_logged(command, args.attempt, 'trainer'))
    require(not trainer_args and args.runtime_id and args.scratch, 'Probe inputs required')
    if args.mode == 'probe-child':
        write_json(args.attempt / 'profile.json', live_profile(args.runtime_id, args.scratch))
    else:
        command = [sys.executable, '-B', '-u', __file__, 'probe-child', '--approved-gpu',
                   '--attempt', str(args.attempt), '--scratch', str(args.scratch),
                   '--runtime-id', args.runtime_id]
        raise SystemExit(run_logged(command, args.attempt, 'runtime-preflight'))


if __name__ == '__main__':
    main()
