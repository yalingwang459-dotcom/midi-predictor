#!/usr/bin/env python3
"""Read-only same-context component audit; ablations are never generated outputs."""
import argparse, gzip, hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path
import torch
from safetensors.torch import load_file
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.register_written_attack import RegisterWrittenModel, batch, rollout
from training.residual_prefix_memory import ResidualPrefixModel
from training.attack_rollout_diagnostics import diagnose

def sha(data): return hashlib.sha256(data).hexdigest()
def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def decision(model, x, n, anchor):
    core = RegisterWrittenModel.forward(model, x, n)
    residual = model.memory_logits(x, n)
    joint = model(x, n)
    for a, b, c in zip(core, residual, joint):
        assert torch.equal(a + b, c)
    classes = torch.arange(255)
    valid = (anchor + classes - 127 >= 0) & (anchor + classes - 127 <= 127)
    vectors = [z[0][0] for z in (core, residual, joint)]
    modes = [int(v.masked_fill(~valid, -torch.inf).argmax()) for v in vectors]
    winner = modes[2]
    competitor_scores = vectors[2].masked_fill(~valid, -torch.inf).clone()
    competitor_scores[winner] = -torch.inf
    runner = int(competitor_scores.argmax())
    return dict(core_delta=modes[0]-127, residual_delta=modes[1]-127,
                joint_delta=winner-127, runner_delta=runner-127,
                core_margin=float(vectors[0][winner]-vectors[0][runner]),
                residual_margin=float(vectors[1][winner]-vectors[1][runner]),
                joint_margin=float(vectors[2][winner]-vectors[2][runner]))

def onset(events, kind):
    pitches = [e['pitch'] for e in events]
    if kind == 'bound': return next((i for i, p in enumerate(pitches) if p in (0,127)), None)
    run = 1; direction = None
    for i in range(1, len(pitches)):
        d = pitches[i] - pitches[i-1]
        if kind == 'same24': run = run+1 if d == 0 else 1
        else:
            sign = 1 if d > 0 else -1
            if abs(d) in (1,2): run = run+1 if direction == sign else 2; direction = sign
            else: run = 1; direction = None
        if run >= 24: return i
    return None

def summarize(records):
    c = Counter()
    for d in records:
        c['contexts'] += 1
        for k in ('core', 'residual'):
            c[k+'_agrees_joint'] += d[k+'_delta'] == d['joint_delta']
            c[k+'_same_sign_joint'] += (d[k+'_delta'] > 0)-(d[k+'_delta'] < 0) == (d['joint_delta'] > 0)-(d['joint_delta'] < 0)
            c[k+'_negative_winner_margin'] += d[k+'_margin'] < 0
        c['components_disagree'] += d['core_delta'] != d['residual_delta']
        c['joint_differs_both'] += d['joint_delta'] not in (d['core_delta'],d['residual_delta'])
    return dict(sorted(c.items()))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--verify', action='store_true'); args = ap.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    source = ROOT/'training/reports/prefix-memory-v131-training.json'
    training = json.loads(source.read_text()); assert training['complete']
    data = module('data132','scripts/train-prefix-memory-v131.py')
    rows,old,horn,val,new,views,_,_,_,ds,ws,nd,nw,hashes,vocals = data.setup()
    assert hashes == training['protocol']['source_hashes']
    fresh = module('fresh132','scripts/evaluate-future-attacks-v113.py')
    fr,rr,fv,ft,fs = fresh.prepare()
    long = training['results'][0]['curve'][-1]['purcell_long']['details']
    # Use exact admitted indices selected by the pre-existing source audit.
    from training.source_motion_categories import observed_motion
    long_ids = [i for i in vocals if observed_motion(rows[i]['observed'])['equal_attacks'] >= 8]
    assert len(long_ids) == len(long) == 6
    report = dict(experiment='v132 read-only component and cross-model same-context audit',
      training_sha256=sha(source.read_bytes()),
      scope='All four fixed v131 final512 models, all30 reused prefixes and96 native attacks. Components evaluated only on actual full-model contexts. No ablation rollout, new weights, optimizer, rules, or production change. Component modes are not independent trained models; margins decompose only the joint winner versus its runner-up, not global musical quality or causation.',
      updates=0, installed=False, source=[], trajectories=[], summaries=[])
    with torch.inference_mode():
      for seed in (17,29):
        arms = {a['variant']:a for a in training['results'] if a['seed']==seed}
        models = {}
        for mode, arm in arms.items():
            point = arm['curve'][-1]; path = ROOT/point['weight_path']
            assert sha(path.read_bytes()) == point['weight_sha256']
            model = ResidualPrefixModel(len(nd),len(nw),mode)
            model.load_state_dict(load_file(str(path))); model.eval(); models[mode] = model
            for i in long_ids:
                x,n,y,anchors = batch(rows,[i],views,{v:k for k,v in enumerate(nd)},{v:k for k,v in enumerate(nw)})
                d = decision(model,x,n,int(anchors[0]))
                report['source'].append(dict(seed=seed,mode=mode,index=i,target_delta=int(y[0,0])-127,**d))
        for mode, model in models.items():
            all_records=[];selected={k:[] for k in ('same24','directional24','bound')};cross=Counter()
            for k, roster in enumerate(rr):
                contexts=[]
                class Recorder(torch.nn.Module):
                    def forward(self,x,n):
                        contexts.append((x.clone(),n.clone())); return model(x,n)
                i = roster['record_index']
                out = rollout(Recorder(),fr[i],ft[i],fs[i],nd,nw,True,96)
                saved = arms[mode]['curve'][-1]['cases96'][k]
                assert out['events'] == saved['events'] and out['stopped'] == saved['stopped']
                assert len(contexts) == len(out['events']) == 96
                records=[]; anchor=fr[i]['observed'][-1]['pitch']
                other='history' if mode=='token' else 'token'
                for step,((x,n),event) in enumerate(zip(contexts,out['events'])):
                    d=decision(model,x,n,anchor); cf=decision(models[other],x,n,anchor)
                    assert anchor + d['joint_delta'] == event['pitch']
                    d.update(step=step,anchor=anchor,other_joint_delta=cf['joint_delta'],
                             input_sha256=sha(x.numpy().tobytes()+n.numpy().tobytes()))
                    records.append(d); anchor=event['pitch']
                    cross['contexts']+=1;cross['same_pitch_decision']+=d['joint_delta']==cf['joint_delta']
                triggers={name:onset(out['events'],name) for name in selected}
                diagnostics=diagnose(out['events'])
                assert (triggers['same24'] is not None) == (diagnostics['longest_same_pitch_run'] >= 24)
                assert (triggers['directional24'] is not None) == (diagnostics['longest_stepwise_same_direction_notes'] >= 24)
                assert (triggers['bound'] is not None) == (diagnostics['physical_midi_bound_attacks'] > 0)
                for name,at in triggers.items():
                    if at is not None:selected[name].append(records[at])
                report['trajectories'].append(dict(seed=seed,mode=mode,roster_index=k,triggers=triggers,records=records))
                all_records.extend(records)
            report['summaries'].append(dict(seed=seed,mode=mode,all=summarize(all_records),
                trigger_contexts={name:summarize(vals) for name,vals in selected.items()},
                cross_model_on_identical_native_contexts=dict(cross)))
            print('AUDITED',seed,mode,report['summaries'][-1],flush=True)
    payload=json.dumps(report,sort_keys=True,separators=(',',':')).encode()
    archive=ROOT/'training/research-archives/prefix-components-v132.json.gz'
    summary=ROOT/'training/reports/prefix-components-v132.json'
    small={k:v for k,v in report.items() if k!='trajectories'}
    small.update(archive_path=str(archive.relative_to(ROOT)),uncompressed_sha256=sha(payload),
                 native96_replays=120,context_decision_decompositions=23040,source_decision_decompositions=24)
    if args.verify:
        assert gzip.decompress(archive.read_bytes())==payload
        assert json.loads(summary.read_text())==small
        print('VERIFIED: independently reloaded all models;120 native96 replays and all component/cross-model decisions identical',flush=True)
    else:
        assert not archive.exists() and not summary.exists()
        archive.write_bytes(gzip.compress(payload,mtime=0));summary.write_text(json.dumps(small,indent=2)+'\n')
if __name__=='__main__':main()
