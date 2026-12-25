import base64
import json
import os
import sys
from importlib.metadata import PackagePath
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import d8b_runtime as runtime


def test_wheel_lock_checks():
    versions = runtime.locked_versions()
    assert len(versions) == 52
    assert versions['pyarrow'] == '18.1.0'
    assert versions['torch'] == '2.7.1+cu126'
    assert versions['torchvision'] == '0.22.1+cu126'
    assert versions['nvidia-cudnn-cu12'] == '9.5.1.17'
    assert versions['rasterio'] == '1.4.3' and versions['pyproj'] == '3.7.1'


def test_mapped_path_parsing_rejects_deleted_binary():
    raw = ('ffff-aaaa r-xp 123 00:00 4 /venv/lib/libcudnn.so.9\n'
           'ffff-bbbb r--p 123 00:00 4 /venv/lib/libcudnn.so.9\n'
           'ffff-bbbb r--p 123 00:00 4 /driver/libcuda.so.1\n')
    assert {p.name for p in runtime.loaded_paths(raw)} == {'libcudnn.so.9'}
    with pytest.raises(ValueError, match='Deleted'):
        runtime.loaded_paths(raw.replace('libcudnn.so.9', 'libcudnn.so.9 (deleted)'))


@pytest.fixture
def provider(tmp_path, monkeypatch):
    root = tmp_path/'provider'
    root.mkdir()
    monkeypatch.setattr(runtime, 'COLAB_DRIVER_DIR', root)
    monkeypatch.setattr(runtime, 'COLAB_DRIVER_SEARCH', tmp_path/'scratch')
    # CPU fixtures exercise the path policy without requiring root or Windows symlink privileges.
    monkeypatch.setattr(runtime, 'require_trusted_path', lambda _: None)
    for name in ('libcuda.so.1', 'libnvidia-ml.so.1', 'libEGL.so.1'):
        (root/name).write_text(name)
    return root


def test_provider_sources_filter_and_reject_toolkit(provider):
    assert set(runtime.provider_driver_sources()) == {'libcuda.so.1', 'libnvidia-ml.so.1'}
    (provider/'libcudart.so.12').write_text('unexpected')
    with pytest.raises(ValueError, match='toolkit'):
        runtime.provider_driver_sources()


@pytest.mark.parametrize('target', ['../libcuda.so.1', '/outside/libcuda.so.1', 'libnvidia-ml.so.1'])
def test_driver_link_rejects_escape_or_other_family(provider, monkeypatch, target):
    monkeypatch.setattr(Path, 'readlink', lambda _: Path(target))
    with pytest.raises(ValueError, match='Unsafe driver library link'):
        runtime.driver_link_target(provider/'libcuda.so.1')


def test_colab_driver_environment_projects_only_driver_aliases(provider, monkeypatch):
    links = {}
    def symlink(path, target):
        path.touch()
        links[path] = target

    monkeypatch.setattr(Path, 'symlink_to', symlink)
    monkeypatch.setattr(Path, 'is_symlink', lambda path: path in links)
    monkeypatch.setattr(Path, 'readlink', lambda path: links[path])
    for path in (str(provider) + ':/toolkit', '/foreign'):
        with pytest.raises(ValueError, match='Unexpected inherited'):
            runtime.colab_driver_environment({'LD_LIBRARY_PATH': path})
    clean = runtime.colab_driver_environment({'LD_LIBRARY_PATH': str(provider),
                                              'PYTHONPATH': 'foreign', 'LD_PRELOAD': 'foreign', 'PATH': 'path'})
    assert clean == {'LD_LIBRARY_PATH': str(runtime.COLAB_DRIVER_SEARCH), 'PATH': 'path'}
    assert runtime.provider_driver_aliases(clean) == runtime.provider_driver_sources()
    with pytest.raises(ValueError, match='Unexpected NVIDIA'):
        runtime.provider_driver_aliases({'LD_LIBRARY_PATH': str(provider)})
    scoped_cuda = runtime.COLAB_DRIVER_SEARCH/'libcuda.so.1'
    links[scoped_cuda] = provider/'libEGL.so.1'
    with pytest.raises(ValueError, match='Unsafe NVIDIA driver search link'):
        runtime.provider_driver_aliases(clean)
    links[scoped_cuda] = provider/'libcuda.so.1'
    (runtime.COLAB_DRIVER_SEARCH/'libcudnn.so.9').touch()
    with pytest.raises(ValueError, match='search inventory'):
        runtime.provider_driver_aliases(clean)


def test_driver_profile_records_hashes_and_rejects_foreign_mapping(provider, monkeypatch):
    version = '580.82.07'
    aliases = {name+'.so.1': provider/f'{name}.so.{version}' for name in runtime.CORE_DRIVERS}
    for path in aliases.values():
        path.write_text(path.name)
    mapped = set(aliases.values())
    monkeypatch.setattr(runtime, 'loaded_paths', lambda *args: mapped)
    record = runtime.provider_driver_record(version, aliases, '')
    assert record['identity']['search_path'] == str(runtime.COLAB_DRIVER_SEARCH)
    assert record['identity']['sha256'] == {str(p): runtime.sha256(p) for p in mapped}
    assert set(record['mapped_paths']) == set(map(str, mapped))
    with pytest.raises(ValueError, match='driver version'):
        runtime.provider_driver_record('581.01.02', aliases, '')
    mapped.add(provider.parent/f'libcuda.so.{version}')
    with pytest.raises(ValueError, match='competing'):
        runtime.provider_driver_record(version, aliases, '')


def test_logged_environment_reaches_nested_child(tmp_path):
    probe = ('import os, subprocess, sys\n'
             'subprocess.run([sys.executable, "-c", "import os; print(os.environ[\'D8_TEST_DRIVER_SEARCH\'])"], '
             'check=True)\n')
    attempt = tmp_path/'nested'
    env = dict(os.environ, D8_TEST_DRIVER_SEARCH='driver-only')
    assert runtime.run_logged([sys.executable, '-c', probe], attempt, 'nested', env=env) == 0
    assert (attempt/'child.log').read_text().strip() == 'driver-only'


def test_mapped_library_wheel_owner_and_actual_sha(tmp_path, monkeypatch):
    owners, paths = [], set()
    for stem, version in [('cudnn', 9), ('cublas', 12), ('cudart', 12)]:
        path = tmp_path / f'lib{stem}.so.{version}'
        path.write_bytes(stem.encode())
        entry = PackagePath(path.name)
        digest = base64.urlsafe_b64encode(bytes.fromhex(runtime.sha256(path))).decode().rstrip('=')
        entry.hash = SimpleNamespace(mode='sha256', value=digest)
        owners.append(SimpleNamespace(files=[entry], metadata={'Name': f'nvidia-{stem}-cu12'},
                                      locate_file=lambda filename: tmp_path/filename))
        paths.add(path)
    monkeypatch.setattr(runtime, 'loaded_paths', lambda _: paths)
    assert len(runtime.library_record('', owners)) == 3
    with pytest.raises(ValueError, match='ambiguous or missing'):
        runtime.library_record('', owners + owners[:1])
    with pytest.raises(ValueError, match='ambiguous or missing'):
        runtime.library_record('', owners[:2])
    owners[0].metadata['Name'] = 'nvidia-cudnn-cu13'
    with pytest.raises(ValueError, match='Unexpected CUDA package'):
        runtime.library_record('', owners)
    owners[0].metadata['Name'] = 'nvidia-cudnn-cu12'
    (tmp_path/'libcudnn.so.9').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='RECORD SHA'):
        runtime.library_record('', owners)
    paths.add(tmp_path/'libcudnn.so.9.99')
    with pytest.raises(ValueError, match='mixed loaded CUDA'):
        runtime.library_record('', owners)


def test_bounded_capture_preserves_late_failure(tmp_path):
    work = tmp_path/'attempt'
    child = 'print("beginning")\nprint("Z"*10000)\nraise RuntimeError("late child error")'
    code = runtime.run_logged([sys.executable, '-u', '-c', child], work, 'smoke', limit=256)
    result = json.loads((work/'result.json').read_text())
    assert code == 1 and result == dict(phase='smoke', return_code=1, status='FAILED')
    evidence = (work/'child.log').read_bytes()
    assert evidence.startswith(b'beginning') and b'intermediate output omitted' in evidence
    assert b'Traceback' in evidence and b'late child error' in evidence and len(evidence) < 600
    with pytest.raises(FileExistsError):
        runtime.run_logged([sys.executable, '-c', 'pass'], work, 'smoke')


def test_gpu_cli_fails_before_probe_without_owner_flag(monkeypatch, tmp_path):
    attempt = tmp_path/'attempt'
    monkeypatch.setattr(sys, 'argv', ['preflight', 'probe', '--attempt', str(attempt)])
    with pytest.raises(ValueError, match='owner GPU authorization'):
        runtime.main()
    assert not attempt.exists()


@pytest.mark.parametrize('missing_pyarrow', [False, True], ids=['imports-pass', 'pyarrow-missing'])
def test_application_import_check_records_in_fresh_cpu_child(tmp_path, missing_pyarrow):
    child = """
import sys
from importlib.abc import MetaPathFinder
sys.path.insert(0, sys.argv[1])
if sys.argv[2] == 'True':
    class MissingArrow(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'pyarrow':
                raise ModuleNotFoundError('fixture: missing pyarrow', name=fullname)
    sys.meta_path.insert(0, MissingArrow())
from d8b_runtime import check_application_imports
check_application_imports()
assert 'pyarrow.parquet' in sys.modules
"""
    path = tmp_path/'import-attempt'
    command = [sys.executable, '-B', '-u', '-c', child, str(Path(runtime.__file__).parent), str(missing_pyarrow)]
    expected = int(missing_pyarrow)
    assert runtime.run_logged(command, path, 'runtime-preflight') == expected
    result = json.loads((path/'result.json').read_text())
    assert result['return_code'] == expected
    log = (path/'child.log').read_text()
    assert 'D8 application import check: d8b_train' in log
    if missing_pyarrow:
        assert result['status'] == 'FAILED' and 'fixture: missing pyarrow' in log
        assert 'D8 application import check: d8b_eval' not in log
    else:
        assert result['status'] == 'PASS'
        assert all(f'D8 application import check: {module}' in log for module in runtime.APPLICATION_MODULES)
