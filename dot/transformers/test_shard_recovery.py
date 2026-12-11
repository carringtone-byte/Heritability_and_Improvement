from pathlib import Path
from unittest.mock import patch
import tempfile
import torch
from competence_bank import task,calc
torch.backends.cuda.matmul.allow_tf32=False
dev=torch.device('cuda')
t=task(31,'pilot',2,dev); t['steps']=32
with tempfile.TemporaryDirectory(dir=Path.cwd()/'results') as folder:
    folder=Path(folder)
    ref=calc(31,[t],dev,folder/'ref.pt')
    save=Path.replace
    def stop(self,target):
        out=save(self,target)
        if target.name=='recover.pt':
            raise InterruptedError('simulate an interrupted run after an atomic mid-shard save')
        return out
    try:
        with patch.object(Path,'replace',stop):
            calc(31,[t],dev,folder/'resumed.pt',folder/'recover.pt',recovery_every=7)
    except InterruptedError:
        pass
    else:
        raise AssertionError('test did not interrupt the run')
    resumed=calc(31,[t],dev,folder/'resumed.pt',folder/'recover.pt',recovery_every=7)
    assert ref==resumed
    q,w=[torch.load(folder/f'{v}.pt',weights_only=True) for v in ('ref','resumed')]
    assert all(torch.equal(c[k],d[k]) for c,d in zip(q['checkpoints'],w['checkpoints'],strict=True) for k in ('E','U'))
    print('Interrupted/resumed CUDA run matched every weight tensor and readout exactly.')

