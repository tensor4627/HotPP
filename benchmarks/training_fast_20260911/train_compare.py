"""Same-data/order/budget training comparison through the real Lightning path."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from hotpp.data.ptdata import PtData
from hotpp.data.utils import atoms_collate_fn
from hotpp.model.model_interface import LitAtomicModule
from probe import setup, BASE, DATA, PROPS
from loader_probe import BatchGather, unwrap

parser = argparse.ArgumentParser()
parser.add_argument('--label',required=True)
parser.add_argument('--mode',default='none')
parser.add_argument('--optimizer',default='auto')
parser.add_argument('--batch',type=int,default=16)
parser.add_argument('--epochs',type=int,default=50)
parser.add_argument('--workers',type=int,default=0)
parser.add_argument('--pin',action='store_true')
parser.add_argument('--cache',default='ordinary',choices=['ordinary','cpu','cuda'])
parser.add_argument('--method',default='')
parser.add_argument('--long-range',action='store_true')
parser.add_argument('--compile-mode',default='default')
args = parser.parse_args()
run = BASE/args.label
run.mkdir(exist_ok=False)
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, config = setup(method=args.method or None)
config.update(device='cuda',workDir=str(run))
config['Train'].update(maxEpoch=args.epochs,evalTest=False)
config['Train']['acceleration'] = dict(mode=args.mode,compileMode=args.compile_mode,longRange=args.long_range)
config['Train']['Optimizer']['implementation'] = args.optimizer
config['Data'].update(trainBatch=args.batch,numWorkers=args.workers,pinMemory=args.pin)
initial = hashlib.sha256()
for key,value in model.state_dict().items():
    initial.update(key.encode()); initial.update(value.cpu().numpy().tobytes())
(run/'manifest.json').write_text(json.dumps(dict(arguments=vars(args),initial_weights_sha256=initial.hexdigest(),config=config,
    environment=dict(torch=torch.__version__,lightning=pl.__version__,gpu=torch.cuda.get_device_name(),
        inductor_cache=os.environ.get('TORCHINDUCTOR_CACHE_DIR'),triton_cache=os.environ.get('TRITON_CACHE_DIR')),
    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('hotpp/training.py'),Path('hotpp/training_long_range.py'),Path('hotpp/training_pme.py'),Path('hotpp/model/model_interface.py'),Path(__file__)]}),indent=2)+'\n')
train_path = BASE/'train_with_cells.pt' if args.method else DATA/'train.pt'
valid_path = BASE/'valid_with_cells.pt' if args.method else DATA/'valid.pt'
train = PtData(str(train_path)); valid = PtData(str(valid_path))
train_data = train if args.cache == 'ordinary' else BatchGather(train,args.cache)
if args.cache == 'cuda' and (args.workers or args.pin): raise ValueError('CUDA gather requires workers=0 and no pinning')
generator = torch.Generator().manual_seed(20260912)
train_loader = DataLoader(train_data,batch_size=args.batch,shuffle=True,generator=generator,
    collate_fn=atoms_collate_fn if args.cache == 'ordinary' else unwrap,num_workers=args.workers,
    persistent_workers=args.workers>0,pin_memory=args.pin)
valid_loader = DataLoader(valid,batch_size=16,shuffle=False,collate_fn=atoms_collate_fn,num_workers=0,pin_memory=False)

class Progress(pl.Callback):
    def __init__(self):
        self.curve = []
        self.best = float('inf')
        self.total_train = self.total_validation = self.total_save = 0.
        self.started = time.perf_counter()
    def on_train_epoch_start(self,trainer,module):
        torch.cuda.synchronize(); self.epoch_started = time.perf_counter()
    def on_validation_start(self,trainer,module):
        torch.cuda.synchronize(); self.validation_started = time.perf_counter()
        self.epoch_train = self.validation_started-self.epoch_started
        self.total_train += self.epoch_train
        self.accumulated = torch.zeros(6,device=module.device,dtype=torch.float64)
    def on_validation_batch_end(self,trainer,module,outputs,batch,batch_idx,dataloader_idx=0):
        terms = []
        for prop in PROPS:
            value = batch[prop+'_p']; truth = batch[prop+'_t']; weight = batch[prop+'_weight']
            if prop != 'forces':
                divisor = batch['n_atoms'].reshape((-1,)+(1,)*(value.ndim-1))
                value,truth = value/divisor,truth/divisor
            residual = (value.double()-truth.double())*weight
            terms.extend([residual.square().sum(),(weight != 0).sum().double()])
        self.accumulated += torch.stack(terms)
    def on_validation_end(self,trainer,module):
        torch.cuda.synchronize()
        elapsed_validation = time.perf_counter()-self.validation_started
        self.total_validation += elapsed_validation
        raw = self.accumulated.cpu().tolist()
        loss = float(trainer.callback_metrics['val_loss'])
        row = dict(epoch=trainer.current_epoch+1,step=trainer.global_step,train_seconds=self.epoch_train,
            validation_seconds=elapsed_validation,cumulative_train_seconds=self.total_train,
            wall_seconds=time.perf_counter()-self.started,val_loss=loss,
            energy_rmse_eV_atom=(raw[0]/raw[1])**.5,forces_rmse_eV_A=(raw[2]/raw[3])**.5,
            virial_rmse_eV_atom=(raw[4]/raw[5])**.5,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        self.curve.append(row)
        (run/'curve.json').write_text(json.dumps(self.curve,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        if loss < self.best:
            self.best = loss
            before = time.perf_counter()
            trainer.save_checkpoint(run/'best.ckpt')
            torch.save(module.model,run/'best.pt')
            self.total_save += time.perf_counter()-before
            (run/'selection.json').write_text(json.dumps(row,indent=2)+'\n')

module = LitAtomicModule(model,config)
progress = Progress()
trainer = pl.Trainer(accelerator='gpu',devices=1,precision='32-true',inference_mode=False,
    max_epochs=args.epochs,callbacks=[progress],logger=False,enable_checkpointing=False,
    enable_progress_bar=False,num_sanity_val_steps=0,gradient_clip_val=10.,check_val_every_n_epoch=1,
    log_every_n_steps=20)
with torch._dynamo.config.patch(recompile_limit=64,fail_on_recompile_limit_hit=True):
    trainer.fit(module,train_loader,valid_loader)
trainer.save_checkpoint(run/'last.ckpt')
torch.save(module.model,run/'last.pt')
(run/'completed.json').write_text(json.dumps(dict(epochs=trainer.current_epoch,steps=trainer.global_step,
    train_seconds=progress.total_train,validation_seconds=progress.total_validation,checkpoint_seconds=progress.total_save,
    wall_seconds=time.perf_counter()-progress.started,
    compiler_counters={key:dict(value) for key,value in torch._dynamo.utils.counters.items()}),indent=2)+'\n')
