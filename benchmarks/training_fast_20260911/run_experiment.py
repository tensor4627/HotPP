"""GPU idle gate and terminal process record for one authorized experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command
if command and command[0] == '--': command = command[1:]
if not command: raise ValueError('missing command')
state = dict(command=command, started=time.time(), gpu_gate=[], status='waiting_for_idle')
path = BASE / (args.name+'_process.json')
def save(): path.write_text(json.dumps(state, indent=2)+'\n')
save()
idle = 0
while idle < 2:
    query = subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used','--format=csv,noheader,nounits'], text=True).strip()
    util = int(query.split(',')[1])
    state['gpu_gate'].append(dict(time=time.time(), reading=query))
    idle = idle+1 if util <= 10 else 0
    save()
    print('GPU gate: '+query, flush=True)
    if idle < 2: time.sleep(36)
with (BASE / (args.name+'.log')).open('w') as log:
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    state.update(pid=child.pid, status='running', worker_started=time.time())
    save()
    print('Worker PID '+str(child.pid), flush=True)
    code = child.wait()
state.update(status='complete' if code == 0 else 'failed', exit_code=code, finished=time.time())
save()
print(json.dumps(state), flush=True)
sys.exit(code)
