"""Run preparation, fresh MURSA experiments, and optional baseline comparison."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def run(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mursa-only',action='store_true',help='Run MURSA without the unavailable original baseline implementations')
    args=ap.parse_args()
    if not args.mursa_only and not (ROOT/'Baseline_Implementations/baseline_config.json').is_file():
        ap.error('Original baseline implementations and baseline_config.json are required. Use --mursa-only for provisional MURSA runs.')
    run('prepare_data.py')
    run('run_experiments.py','--root','Datasets','--out','Results/Fresh')
    if not args.mursa_only:
        run('run_baselines.py')
    run('Statistical_Analysis/analyse_fresh.py')
