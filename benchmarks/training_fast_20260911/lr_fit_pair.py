"""Sequential same-budget long-range fits, under one external GPU idle gate."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--method',choices=['ewald','pme'],required=True)
parser.add_argument('--epochs',type=int,default=2)
args = parser.parse_args()
rows = []
for optimized in (False, True):
    label = f'train_{args.method}_{"fast" if optimized else "eager"}{args.epochs}'
    command = [sys.executable,str(base/'train_compare.py'),'--label',label,'--method',args.method,'--epochs',str(args.epochs)]
    if optimized:
        command += ['--mode','compile' if args.method=='ewald' else 'layout','--long-range','--optimizer','fused','--pin']
    before = subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used','--format=csv,noheader'],text=True).strip()
    started = time.time()
    with (base/(label+'.log')).open('w') as log:
        code = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    row = dict(label=label,command=command,gpu_before=before,started=started,finished=time.time(),exit_code=code)
    rows.append(row)
    (base/(f'lr_fit_{args.method}.json')).write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(row),flush=True)
    if code: sys.exit(code)
