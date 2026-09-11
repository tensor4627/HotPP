"""Exercise the production entry point, validation and checkpoint restoration."""
import argparse
import json
import os
from pathlib import Path
import sys

# Optional experiment-local logger dependency; the production model is unchanged.
dependencies = Path(__file__).resolve().parent/'cli_dependencies'
if dependencies.exists():
    sys.path.insert(0, str(dependencies))
import torch
import yaml
from probe import BASE, DATA
from hotpp.entrypoints.train import main
from hotpp.logger import set_logger

parser = argparse.ArgumentParser()
parser.add_argument('--method', choices=['short', 'pme'], default='pme')
parser.add_argument('--label')
args = parser.parse_args()
run = BASE/(args.label or 'cli_smoke_'+args.method)
run.mkdir(exist_ok=False)
config = yaml.safe_load((BASE/'input.yaml').read_text())
config.update(workDir=str(run),seed=20260911)
config['Data'].update(path=str(DATA),meta=str(BASE/'metadata.yaml'),pinMemory=True,numWorkers=0)
if args.method == 'pme':
    config['Data'].update(path=str(BASE),trainSet='train_with_cells.pt',testSet='valid_with_cells.pt')
    config['Model']['longRange'] = dict(method='pme',targetProp=['charge','dipole'])
config['Train'].update(maxEpoch=1,maxStep=1000,evalTest=False,evalStepInterval=.5)
config['Train']['Optimizer']['implementation'] = 'fused'
config['Train']['acceleration'] = dict(mode='compile',compileMode='default',longRange=args.method == 'pme')
(run/'input.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
os.chdir(run)
set_logger(level=['INFO','DEBUG'],log_path='log.txt')
main(input_file=str(run/'input.yaml'),output_folder='out')
checkpoint = torch.load(run/'out/best.ckpt',map_location='cpu',weights_only=False)
assert not any('runtime' in name for name in checkpoint['state_dict'])
model = torch.load(run/'out/best.pt',map_location='cpu',weights_only=False)
assert type(model).__name__ == 'MultiAtomicModule'
assert type(model.models['main']).__name__ == 'MiaoNet'
assert all('runtime' not in name for name in model.state_dict())
(run/'verified.json').write_text(json.dumps(dict(global_step=checkpoint['global_step'],
    checkpoint_keys=len(checkpoint['state_dict']),ordinary_model_type=type(model.models['main']).__name__),indent=2)+'\n')
