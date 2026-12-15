"""One-time stop of the exact platform supervisor after verified screen success.

Preserves all files. Does not train, infer, delete or stop unrelated processes.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback

TASK = Path('/root/autodl-tmp/ei_reproduction_20261017')
OUT = TASK / 'code/reproduction/innovation_seed0_prompt_gate_20261019'
COMMAND = ['/bin/supervisord', '-c', '/init/supervisor/supervisor.ini']


def now():
    return datetime.now().astimezone().isoformat()


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(name, data):
    with (OUT / name).open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def identity():
    found = []
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args = [x.decode() for x in p.read_bytes().split(b'\0') if x]
            if args == COMMAND:
                parts = (p.parent / 'stat').read_text().rsplit(') ', 1)[1].split()
                require(parts[0] not in ['Z', 'X'], 'Supervisor not live')
                found.append({'pid': int(p.parent.name), 'starttime': parts[19], 'command': args})
            if any(x.endswith('/prompt_gate_seed0_20261019.py') for x in args) and 'train' in args:
                require(False, 'Training command still exists')
        except (FileNotFoundError, PermissionError, UnicodeDecodeError):
            continue
    require(len(found) == 1, 'Supervisor exact match is not unique')
    return found[0]


def prechecks(audit_sha, report_sha, review_sha):
    require(sha(OUT / 'server_completion_audit.json') == audit_sha, 'Completion audit changed')
    require(sha(OUT / 'completion_analysis.md') == report_sha, 'Result analysis changed')
    require(sha(OUT / 'completion_review.json') == review_sha, 'Review changed')
    audit = read(OUT / 'server_completion_audit.json')
    review = read(OUT / 'completion_review.json')
    require(audit['state'] == 'verified' and audit['pipeline_exit'] == 0, 'Unverified audit')
    require(review['state'] == 'passed' and all(x['passed'] for x in review['reviews']), 'Review not passed')
    require(review['local_small_results_verified'], 'Local records not verified')
    require(int((TASK / 'logs/prompt_gate_seed0_screen_20261019.exit').read_text()) == 0, 'Bad pipeline exit')
    require(not (OUT / 'screen/failed.json').exists(), 'Failed run')
    done = read(OUT / 'screen/completed.json')
    started = read(OUT / 'screen/started.json')
    require(not Path('/proc', str(started['pid'])).exists(), 'Training PID remains')
    require(done['state'] == 'completed' and done['seed'] == 0 and done['iterations'] == 1470, 'Incomplete screen')
    require(done['gate_parameters_changed'] and done['source_inputs_unchanged'], 'Bad integrity receipt')
    cp = Path(done['checkpoint'])
    require(cp.is_relative_to(OUT / 'outputs'), 'Unexpected checkpoint scope')
    require(cp.exists() and done['checkpoint_sha256'] == audit['checkpoint_sha256'], 'Checkpoint receipt mismatch')
    require(cp.stat().st_size > 0 and sha(cp) == audit['checkpoint_sha256'], 'Checkpoint content changed')
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
    require(not gpu, 'Other GPU task exists; leave instance on')
    return identity()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audit-sha', required=True)
    p.add_argument('--report-sha', required=True)
    p.add_argument('--review-sha', required=True)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    current = prechecks(args.audit_sha, args.report_sha, args.review_sha)
    if args.check_only:
        print(json.dumps({'state': 'checks_passed', 'supervisor': current, 'no_stop_performed': True}), flush=True)
        return
    save('shutdown_requested.json', {'time': now(), 'supervisor': current, 'delay_seconds': 60,
                                    'audit_sha256': args.audit_sha, 'report_sha256': args.report_sha,
                                    'review_sha256': args.review_sha, 'stop_script_pid': os.getpid(),
                                    'action': 'SIGTERM unique exact platform supervisor; preserve all files'})
    os.sync()
    time.sleep(60)
    require(prechecks(args.audit_sha, args.report_sha, args.review_sha) == current, 'Supervisor identity changed')
    save('shutdown_invoking.json', {'time': now(), 'supervisor': current, 'signal': 'SIGTERM'})
    os.sync()
    os.kill(current['pid'], signal.SIGTERM)
    save('shutdown_signal_sent.json', {'time': now(), 'supervisor': current, 'syscall_returned': True})
    os.sync()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if not (OUT / 'shutdown_blocked.json').exists():
            save('shutdown_blocked.json', {'time': now(), 'traceback': traceback.format_exc()})
        raise
