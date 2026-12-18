import base64
import json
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
