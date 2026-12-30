#!/usr/bin/env python3
"""scripts/consistency_check.py on several cameras' masks: <out-dir>/<seq>.json each (the flags of the all-camera
fit, stage3_mvfit.py --flags-dir). Existing outputs are kept; runs the cameras in parallel.

python scripts/consistency_flags.py --stage1-root <dir> --seqs cam01_batch01,cam02_batch01 --out-dir <fit>/flags
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def one(seq, a):
    out = os.path.join(a.out_dir, seq + '.json')
    if os.path.exists(out):
        return seq, 'exists', ''
    src = os.path.join(a.stage1_root, seq)
    if not os.path.exists(os.path.join(src, 'masks.zip')):
        return seq, 'no masks', src
    tmp = out + f'.tmp{os.getpid()}'
    res = subprocess.run([sys.executable, os.path.join(HERE, 'consistency_check.py'), '--seq-dir', src, '--out', tmp],
                         capture_output=True, text=True)
    if res.returncode != 0 or not os.path.exists(tmp):
        return seq, f'failed ({res.returncode})', res.stderr[-800:]
    os.replace(tmp, out)
    summary = ' '.join(l for l in res.stdout.splitlines() if l.split(':')[0] in ('boundary', 'jump', 'takeover'))
    return seq, 'done', summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1-root', required=True)
    ap.add_argument('--seqs', required=True, help='comma-separated, e.g. cam01_batch01,cam13_batch01')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    seqs = [s for s in a.seqs.split(',') if s]
    failed = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for seq, state, info in ex.map(lambda s: one(s, a), seqs):
            print(f'[INFO] {seq}: {state} {info}', flush=True)
            failed += state.startswith('failed')
    if failed:
        raise SystemExit(f'[ERROR] {failed} consistency check(s) failed')


if __name__ == '__main__':
    main()
