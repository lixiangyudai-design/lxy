"""Use the verified matched trial with the new additive OCT adapter."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def main():
    previous = HERE.parent / 'module3_cwa_matched_20261130'
    runner = previous / 'run_trial.py'
    guide = previous / 'gate.py'
    paths = {runner: '8914d35c147506e5f8fdd3355954556e50fa50e58bfd9748787d395e5e653273',
             guide: '659edc014ca1797eab8bd58a76e8aaf6d831e9a811537bedbd5f2df31cff026b'}
    assert all(hashlib.sha256(q.read_bytes()).hexdigest() == expected for q, expected in paths.items())
    spec = importlib.util.spec_from_file_location('checked_cwa_trial', runner)
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    trial.HERE = HERE
    assert Path(sys.modules['gate'].__file__).resolve() == HERE / 'gate.py'
    for path, expected in paths.items():
        trial.upstream.pin(path, expected)
    trial.upstream.pin(HERE / 'gate.py')
    trial.upstream.pin(Path(__file__).resolve())
    trial.main()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        with (HERE / 'failure.json').open('x', encoding='utf-8') as handle:
            json.dump(dict(traceback=traceback.format_exc()), handle)
        raise
