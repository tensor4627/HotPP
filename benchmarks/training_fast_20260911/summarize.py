"""Build the measured training summary and standalone scientific comparison."""
import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
summary = {'screens':{}, 'training':{}}
for path in sorted(base.glob('screen_*_r*.json')):
    data = json.loads(path.read_text())
    if 'rows' not in data: continue
    summary['screens'][path.name] = {key:value for key,value in data.items() if key!='rows'}
    summary['screens'][path.name]['rows'] = [{key:value for key,value in row.items()
        if key not in ('traceback','gradients_vs_fp64','gradient_gate_error')} for row in data['rows']]
for path in sorted(base.glob('train_*/completed.json')):
    run = path.parent
    completed = json.loads(path.read_text())
    curve = json.loads((run/'curve.json').read_text())
    manifest = json.loads((run/'manifest.json').read_text())
    selected = json.loads((run/'selection.json').read_text())
    completed.update(arguments=manifest['arguments'],initial_weights_sha256=manifest['initial_weights_sha256'],
        selected=selected,median_epoch_train_s=statistics.median(row['train_seconds'] for row in curve[1:]) if len(curve)>1 else None,
        first_force_rmse_below_1=next((row for row in curve if row['forces_rmse_eV_A']<=1.),None),
        first_val_loss_below_1=next((row for row in curve if row['val_loss']<=1.),None))
    summary['training'][run.name] = completed
for filename in ['pipeline_screen.json','loader_cpu.json','data_audit.json','pme_mesh_audit.json','cells_audit.json']:
    if (base/filename).exists(): summary[filename] = json.loads((base/filename).read_text())
(base/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
fig, axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
for name,label,color in [('train_eager50','Eager FP32','#245caa'),('train_compile50','Compiled FP32','#d26b21')]:
    path = base/name/'curve.json'
    if not path.exists(): continue
    data = json.loads(path.read_text())
    epochs = [row['epoch'] for row in data]
    axes[0,0].plot(epochs,[r['forces_rmse_eV_A'] for r in data],label=label,color=color)
    axes[0,1].plot(epochs,[r['energy_rmse_eV_atom'] for r in data],label=label,color=color)
    axes[1,0].plot([r['wall_seconds'] for r in data],[r['forces_rmse_eV_A'] for r in data],label=label,color=color)
    axes[1,1].plot(epochs,[r['train_seconds'] for r in data],label=label,color=color)
for ax,xlabel,ylabel in zip(axes.flat,['Epoch','Epoch','Wall time (s)','Epoch'],
    ['Validation force RMSE (eV/Å)','Validation energy RMSE (eV/atom)','Validation force RMSE (eV/Å)','Training time per epoch (s)']):
    ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.22); ax.legend(frameon=False)
axes[1,1].set_yscale('log')
fig.suptitle('HotPP 1-layer / 16-channel DPA4C readout: matched 50-epoch training')
fig.savefig(base/'training_comparison.svg')
fig.savefig(base/'training_comparison.png',dpi=170)
plt.close(fig)

pme_runs = [('train_pme_eager5','Original PME','#245caa'),
            ('train_pme_compile5','Grouped compile','#a87512'),
            ('train_pme_split5','Split compile','#bd3b42'),
            ('train_pme_layout5','Layout, eager','#46875b')]
fig, axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
for name,label,color in pme_runs:
    path = base/name/'curve.json'
    if not (base/name/'completed.json').exists(): continue
    data = json.loads(path.read_text())
    epochs = [row['epoch'] for row in data]
    axes[0,0].plot(epochs,[r['forces_rmse_eV_A'] for r in data],marker='o',ms=3,label=label,color=color)
    axes[0,1].plot(epochs,[r['virial_rmse_eV_atom'] for r in data],marker='o',ms=3,label=label,color=color)
    axes[1,0].plot([r['wall_seconds'] for r in data],[r['forces_rmse_eV_A'] for r in data],marker='o',ms=3,label=label,color=color)
    axes[1,1].plot(epochs,[r['train_seconds'] for r in data],marker='o',ms=3,label=label,color=color)
for ax,xlabel,ylabel in zip(axes.flat,['Epoch','Epoch','Wall time (s)','Epoch'],
    ['Validation force RMSE (eV/Å)','Validation virial RMSE (eV/atom)','Validation force RMSE (eV/Å)','Training time per epoch (s)']):
    ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.22); ax.legend(frameon=False,fontsize=8)
axes[1,1].set_yscale('log')
fig.suptitle('HotPP PME: same data, weights and 790 updates (5 epochs)')
fig.savefig(base/'pme_training_comparison.svg')
fig.savefig(base/'pme_training_comparison.png',dpi=170)
plt.close(fig)
# Matplotlib emits trailing spaces in SVG path data; normalize text artifacts.
for path in base.glob('*training_comparison.svg'):
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
print(json.dumps(summary['training'],indent=2))
