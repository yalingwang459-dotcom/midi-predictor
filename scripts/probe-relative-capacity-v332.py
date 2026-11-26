"""Fixed-budget TRAIN memorization diagnostic, never a candidate model."""
import importlib.util
import io
import json
import tarfile
from pathlib import Path
import torch
from safetensors.torch import load,save_file
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('trial',ROOT/'scripts/train-relative-readout-v329.py')
t=importlib.util.module_from_spec(sp);sp.loader.exec_module(t)
from training.relative_note_model_v329 import logits,score

CACHE=Path('/workspace/pretrained-model-cache/relative-capacity-v332')
def main():
    records,vocab,tensors,_=t.setup();CACHE.mkdir(exist_ok=True)
    selection=json.loads((t.REPORT/'macro-model-v324-protocol.json').read_text())['probe']['ids']
    assert len(selection)==96 and len(set(selection))==96
    assert all(records[i]['metadata']['split']=='train' and records[i]['metadata']['requested_length']==16 for i in selection)
    for domain in ('old','new'):
        for kind in ('background','repeat_continue','repeat_exit'):
            assert sum(records[i]['metadata']['domain']==domain and records[i]['metadata']['source_fullhistory_kind']==kind for i in selection)==16
    source=json.loads((t.REPORT/'relative-readout-v329-relative-17.json').read_text())
    archive=t.ARCHIVE/source['archive'];assert t.role.sha(archive)==source['archive_sha256']
    with tarfile.open(archive) as tar:weights=load(tar.extractfile('model.safetensors').read())
    p=json.loads((t.REPORT/'relative-readout-v329-protocol.json').read_text())
    protocol=dict(date='2026-11-26',purpose='Relative-reader trainability only. Reuses existing96 TRAIN-only distinct/previously audited unambiguous probe examples,16perdomain/kind. No new holdout, no native quality trial.',
        ids=selection,initial_archive_sha256=t.role.sha(archive),source_report_sha256=t.role.sha(t.REPORT/'relative-readout-v329-relative-17.json'),
        model_sha256=t.role.sha(ROOT/'training/relative_note_model_v329.py'),implementation_sha256=t.role.sha(Path(__file__)),
        budget=1000,seed=332,lr=.001,objective='PitchCE+.25intervalAuxCE, full encoder and relative head trainable. Unused absolute/temporal parameters get no gradients or optimizer updates. No class weighting, output caps or label edits.',
        success='At least90of96 TRAIN pitch targets fit at final step. Diagnostic threshold only, not music acceptance or deployable checkpoint.',frozen_before_probe=True,installed=False)
    t.role.freeze(t.REPORT/'relative-capacity-v332-protocol.json',protocol)
    def make():
        m=t.make(vocab,'relative',p['parents']['17']);m.load_state_dict(weights,strict=True);return m
    def objective(m):
        h,pitch=logits(m,tensors,selection);y=tensors['y'][selection]
        return torch.nn.functional.cross_entropy(pitch,y[:,0])+.25*torch.nn.functional.cross_entropy(m.interval(h),y[:,3])
    def cohorts(m):
        out={}
        for domain in ('old','new'):
            out[domain]={}
            for kind in ('background','repeat_continue','repeat_exit'):
                ids=[i for i in selection if records[i]['metadata']['domain']==domain and records[i]['metadata']['source_fullhistory_kind']==kind]
                out[domain][kind]=score(m,tensors,ids)
        return out
    model=make();before=cohorts(model);torch.manual_seed(332)
    opt=torch.optim.AdamW(model.parameters(),lr=.001);losses=[];curve=[]
    for step in range(1000):
        model.train();opt.zero_grad(set_to_none=True);value=objective(model);losses.append(float(value.detach()));value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        if (step+1)%100==0:
            curve.append(dict(step=step+1,score=score(model,tensors,selection)))
            print('PROBE',step+1,curve[-1]['score'],flush=True)
            save_file({k:v.contiguous() for k,v in model.state_dict().items()},str(CACHE/f'probe-{step+1}.safetensors'))
            torch.save(dict(optimizer=opt.state_dict(),rng=torch.get_rng_state(),step=step+1,losses=losses),CACHE/f'probe-{step+1}-optimizer.pt')
    rng=torch.get_rng_state().clone();after=cohorts(model)
    replay=make();torch.manual_seed(332);ro=torch.optim.AdamW(replay.parameters(),lr=.001)
    for step in range(1000):
        replay.train();ro.zero_grad(set_to_none=True);value=objective(replay);assert float(value.detach())==losses[step]
        value.backward();torch.nn.utils.clip_grad_norm_(replay.parameters(),1,error_if_nonfinite=True);ro.step()
    t.role.same_tree(model.state_dict(),replay.state_dict());t.role.same_tree(opt.state_dict(),ro.state_dict());assert torch.equal(torch.get_rng_state(),rng)
    for name,param in model.named_parameters():
        if name.startswith(('pitch.','next_pitch.','duration.','duration_emb.','wait.')):assert torch.equal(param,weights[name])
    dest=ROOT/'training/research-archives/relative-capacity-v332';dest.mkdir(exist_ok=True)
    archive=dest/'diagnostic-model-and-optimizer.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        tar.add(CACHE/'probe-1000.safetensors',arcname='model.safetensors');tar.add(CACHE/'probe-1000-optimizer.pt',arcname='optimizer.pt')
    with tarfile.open(archive) as tar:
        w=tar.extractfile('model.safetensors').read();o=tar.extractfile('optimizer.pt').read()
    import hashlib
    assert hashlib.sha256(w).hexdigest()==t.role.sha(CACHE/'probe-1000.safetensors')
    state=torch.load(io.BytesIO(o),weights_only=True,map_location='cpu');assert state['step']==1000
    out=dict(complete=True,diagnostic_only=True,candidate_updates=0,diagnostic_updates=1000,verification_replay_updates=1000,
        protocol_sha256=t.role.sha(t.REPORT/'relative-capacity-v332-protocol.json'),before=before,after=after,curve=curve,losses=losses,
        all_updates_replayed_exactly=True,unused_heads_unchanged=True,archive_sha256=t.role.sha(archive),
        weights_sha256=t.role.sha(CACHE/'probe-1000.safetensors'),optimizer_sha256=t.role.sha(CACHE/'probe-1000-optimizer.pt'),
        capacity_gate_passed=curve[-1]['score']['correct']>=90,installed=False,musicality_verified=False)
    t.role.write(t.REPORT/'relative-capacity-v332-probe.json',out);print('COMPLETE',out['capacity_gate_passed'],flush=True)

if __name__=='__main__':main()
