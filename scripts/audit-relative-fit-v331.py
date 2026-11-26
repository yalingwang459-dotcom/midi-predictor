"""Post-trial TRAIN/DEV fit and same-pitch bias audit; no optimization."""
import importlib.util
import json
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-relative-readout-v329.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.relative_note_model_v329 import logits

def audit(model,tensors,ids):
    correct=pred_same=target_same=0;repeat_mass=0.
    with torch.inference_mode():
        for start in range(0,len(ids),256):
            batch=ids[start:start+256];_,scores=logits(model,tensors,batch)
            last=tensors['pitch'][batch,tensors['lengths'][batch]-1];y=tensors['y'][batch,0];pred=scores.argmax(-1)
            correct+=int((pred==y).sum());pred_same+=int((pred==last).sum());target_same+=int((y==last).sum())
            repeat_mass+=float(scores.softmax(-1)[torch.arange(len(batch)),last].sum())
    return dict(n=len(ids),correct=correct,predicted_same_as_last=pred_same,target_same_as_last=target_same,mean_repeat_probability=repeat_mass/len(ids))

def main():
    records,vocab,tensors,_=t.setup()
    index=json.loads((t.REPORT/'relative-readout-v329-training.json').read_text());p=json.loads((t.REPORT/'relative-readout-v329-protocol.json').read_text())
    protocol=dict(date='2026-11-26',purpose='Exploratory post-trial L16 TRAIN/development fit and repeat bias. No new optimizer steps, output fixes, checkpoint selection or fresh-heldout claim.',
        reports={i['report']:t.role.sha(t.REPORT/i['report']) for i in index['results']},implementation_sha256=t.role.sha(Path(__file__)),optimizer_updates=0,installed=False)
    t.role.freeze(t.REPORT/'relative-fit-v331-protocol.json',protocol)
    results=[]
    for item in index['results']:
        report=json.loads((t.REPORT/item['report']).read_text())
        model=t.make(vocab,report['mode'],p['parents'][str(report['seed'])])
        for phase in ('before','after'):
            if phase=='after':
                archive=t.ARCHIVE/report['archive'];assert t.role.sha(archive)==report['archive_sha256']
                with tarfile.open(archive) as tar:model.load_state_dict(load(tar.extractfile('model.safetensors').read()),strict=True)
            model.eval()
            for split in ('train','development'):
                for domain in ('old','new'):
                    for kind in ('background','repeat_continue','repeat_exit'):
                        ids=[i for i,r in enumerate(records) if r['metadata']['split']==split and r['metadata']['domain']==domain and r['metadata']['requested_length']==16 and r['metadata']['source_fullhistory_kind']==kind]
                        if not ids:continue
                        score=audit(model,tensors,ids)
                        result=dict(label=report['label'],phase=phase,split=split,domain=domain,kind=kind,score=score);results.append(result)
                        if phase=='after' and domain=='old' and kind=='repeat_exit':print(result,flush=True)
    t.role.write(t.REPORT/'relative-fit-v331-audit.json',dict(complete=True,optimizer_updates=0,results=results,installed=False,musicality_verified=False))

if __name__=='__main__':main()
