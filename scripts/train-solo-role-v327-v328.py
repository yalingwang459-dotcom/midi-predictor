"""TRAIN-only solo role intervention, matched pitch/interval objectives in both arms.

v327 explicitly admits one previously quarantined collection for this different
role hypothesis, without claiming its failed four-repeat coverage gate passed.
"""
import gzip
import hashlib
import importlib.util
import io
import json
import random
import sys
import tarfile
from fractions import Fraction as Q
from pathlib import Path

import mido
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

native = module('native325', 'evaluate-macro-native-v325.py')
train = native.t
from training.macro_note_model_v324 import MacroNoteModel, encode_batch, note_arrays

REPORT = ROOT / 'training/reports'
ARCHIVE = ROOT / 'training/research-archives/solo-role-v327-v328'
CACHE = Path('/workspace/pretrained-model-cache/solo-role-v328')
LENGTHS = (1, 2, 3, 4, 8, 16)
STEPS = 200

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def freeze(path, value):
    if path.exists():
        assert json.loads(path.read_text()) == value
    else:
        write(path, value)

def midi_notes(blob):
    midi = mido.MidiFile(file=io.BytesIO(blob))
    active, notes, tick = {}, [], 0
    for event in mido.merge_tracks(midi.tracks):
        tick += event.time
        if event.type == 'note_on' and event.velocity:
            key = (event.channel, event.note)
            assert key not in active
            active[key] = (tick, event.velocity)
        elif event.type == 'note_off' or (event.type == 'note_on' and not event.velocity):
            onset, velocity = active.pop((event.channel, event.note))
            assert tick > onset
            notes.append((onset, tick - onset, event.note, velocity, event.channel))
    assert not active
    notes.sort()
    assert len({n[4] for n in notes}) == 1
    assert all(b[0] >= a[0] + a[1] for a, b in zip(notes, notes[1:]))
    return midi.ticks_per_beat, notes

def prepare():
    ARCHIVE.mkdir(exist_ok=True)
    report = json.loads((REPORT / 'studio-clarinet-v250.json').read_text())
    candidate = ROOT / 'training/research-archives/studio-clarinet-v250/candidates.json.gz'
    assert sha(candidate) == report['candidate_sha256']
    lines = json.loads(gzip.decompress(candidate.read_bytes()))
    assert len(lines) == 5 and len({x['group'] for x in lines}) == 1
    rows, counts = [], []
    with tarfile.open(ROOT / 'training/research-archives/studio-clarinet-v249/source-and-compiler-evidence.tar.gz') as original, tarfile.open(ROOT / 'training/research-archives/studio-clarinet-v250/source-and-compiler-evidence.tar.gz') as compatible:
        for line in lines:
            source = compatible if 'studio-clarinet-v250' in line['source_MIDI_path'] else original
            blob = source.extractfile(line['source_MIDI_path']).read()
            assert hashlib.sha256(blob).hexdigest() == line['source_MIDI_sha256']
            tpb, raw = midi_notes(blob)
            assert len(raw) == len(line['notes'])
            notes = []
            for i, (onset, duration, pitch, velocity, _) in enumerate(raw):
                old = line['notes'][i]
                assert old['pitch'] == pitch and old['velocity'] == velocity
                assert old['start_beat'] == onset / tpb
                assert old['duration_beats'] == (onset + duration) / tpb - onset / tpb
                wait = 0 if i == 0 else onset - raw[i-1][0] - raw[i-1][1]
                notes.append(dict(pitch=pitch, velocity=velocity,
                    duration_quarters=str(Q(duration, tpb)), wait_quarters=str(Q(wait, tpb))))
            for target in range(1, len(notes)):
                for length in LENGTHS:
                    rows.append(dict(work_group=line['group'], piece=line['line'], target_index=target,
                        requested_length=length, split='train', input=notes[max(0,target-length):target],
                        target=notes[target], interval=notes[target]['pitch']-notes[target-1]['pitch']))
            counts.append(dict(piece=line['line'], attacks=len(raw), successors=len(raw)-1))
    assert len(rows) == 3568 * 6
    path = ARCHIVE / 'solo-rows.json.gz'
    payload = gzip.compress(json.dumps(rows, separators=(',', ':')).encode(), mtime=0)
    if path.exists():
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    protocol = dict(date='2026-11-26', phase='v327_role_hypothesis_training_admission',
        source_report_sha256=sha(REPORT/'studio-clarinet-v250.json'), source_candidates_sha256=sha(candidate),
        dataset_sha256=sha(path), collection_groups=1, pieces=counts,
        source_role='Single-staff solo clarinet technical caprices; not listener-approved aesthetic gold.',
        admission='Entire five-piece Cavallini collection admitted TRAIN-only for role intervention. Previous failed four-identical-note coverage requirement remains failed; no claim to fill that gap. No within-collection holdout, no relabelled existing quarantine reports.',
        duration_contract='Compiled performance attacks/durations/gaps, ties sustained, articulations retained. Rational quarter labels, normalized to fixed 80 BPM only in downstream runtime. No source-symbol/tie observer claim.',
        rights='Original typesetter Public Domain declarations and attribution remain in v249/v250 archives. No new clearance for other training data or resulting mixed models.',
        lineage='Previous exact whole-span collision audit is limited; reused DEV and no fresh solo holdout. Not a novelty/copyright guarantee.',
        new_works=0, newly_admitted_existing_pieces=5, optimizer_updates=0, installed=False)
    freeze(REPORT/'solo-role-v327-protocol.json', protocol)
    return rows

def setup():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    records, vocab, tensors, lookup = train.setup()
    rows = prepare()
    arrays = [note_arrays(r['input']) for r in rows]
    solo = dict(pitch=torch.stack([x[0] for x in arrays]), interval=torch.stack([x[1] for x in arrays]),
        numeric=torch.stack([x[2] for x in arrays]), lengths=torch.tensor([x[3] for x in arrays]),
        y=torch.tensor([[r['target']['pitch'], 0, 0, r['interval']+127] for r in rows]))
    # Temporal class placeholders are never used by the pitch-only objective.
    combined = {k: torch.cat([tensors[k], solo[k]]) for k in tensors}
    return records, vocab, tensors, lookup, rows, combined

def build_draws(records, lookup, rows):
    pools = {d: sorted({r['metadata']['source_row'] for r in records if r['metadata']['split']=='train' and r['metadata']['domain']==d}) for d in ('old','new')}
    solo_pool = {l: [len(records)+i for i,r in enumerate(rows) if r['requested_length']==l] for l in LENGTHS}
    result = {}
    for seed in (17,29):
        rng, solo_rng = random.Random(seed+327000), random.Random(seed+328000)
        batches = []
        for _ in range(STEPS):
            common = [lookup[d,rng.choice(pools[d]),l] for d in pools for l in LENGTHS for j in range(4)]
            extra = [lookup[d,rng.choice(pools[d]),l] for d in pools for l in LENGTHS for j in range(2)]
            solo_extra = [solo_rng.choice(solo_pool[l]) for l in LENGTHS for j in range(4)]
            batches.append(dict(control=common+extra, solo=common+solo_extra))
        result[str(seed)] = batches
    return result

def new_model(vocab, cp):
    # No new random parameter rows: both arms start with byte-identical v324 weights.
    model = MacroNoteModel(len(vocab['duration_quarters']), len(vocab['wait_quarters']))
    model.load_state_dict(load_file(cp['weights']), strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(('pitch_emb.', 'interval_emb.', 'numeric.', 'input.', 'position.', 'rnn.', 'pitch.', 'interval.')))
    return model

def loss(model, tensors, ids):
    h = encode_batch(model, tensors, ids)
    y = tensors['y'][ids]
    return torch.nn.functional.cross_entropy(model.pitch(h), y[:,0]) + .25 * torch.nn.functional.cross_entropy(model.interval(h), y[:,3])

def run_train(model, tensors, batches, seed, callback=None, expected=None):
    torch.manual_seed(seed+32800)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001)
    losses=[]
    for step, ids in enumerate(batches):
        model.train()
        opt.zero_grad(set_to_none=True)
        value=loss(model,tensors,ids)
        losses.append(float(value.detach()))
        if expected is not None:
            assert losses[-1] == expected[step], step
        value.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1,error_if_nonfinite=True)
        opt.step()
        if callback and (step+1)%50==0:
            callback(model,opt,step+1,losses)
    return opt,losses

def same_tree(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:same_tree(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):same_tree(x,y)
    else:assert a==b

def main():
    records,vocab,tensors,lookup,rows,combined=setup()
    draws=build_draws(records,lookup,rows)
    freeze(REPORT/'solo-role-v328-draws.json',draws)
    runs=json.loads((REPORT/'macro-model-v324-training.json').read_text())['results']
    parents={r['seed']:r['checkpoints'][-1] for r in runs if r['label']!='diagnostic'}
    for cp in parents.values():assert sha(Path(cp['weights']))==cp['weight_sha256']
    cases=json.loads((REPORT/'macro-native-v325-protocol.json').read_text())['cases']
    names=set(json.loads((REPORT/'macro-native-v325-protocol.json').read_text())['greedy_unique_case_names'])
    unique=[c for c in cases if c['name'] in names]
    protocol=dict(date='2026-11-26', parents=parents, seeds=[17,29], arms=['control','solo'],updates_each=STEPS,
        objective='PitchCE + .25 intervalAuxCE in BOTH arms; lr1e-4 AdamW fresh optimizers. Encoder/pitch/interval trainable. Temporal heads/embeddings frozen. Their outputs can still change through encoder updates; not a rhythm-training trial. Solo rhythm values remain exact observed continuous inputs; no rounding or vocabulary admission.',
        batches='72 each: common48 mixed(24/domain,4/contextlength). Control extra24 mixed(12/domain,2/contextlength); solo extra24 TRAIN-only solo(4/contextlength). Only extra source role changes. Same parent/dropout stream/step budget within seed.',
        source_admission_sha256=sha(REPORT/'solo-role-v327-protocol.json'), draws_sha256=sha(REPORT/'solo-role-v328-draws.json'),
        implementation_sha256=sha(Path(__file__)), model_sha256=sha(ROOT/'training/macro_note_model_v324.py'),
        native_implementation_sha256=sha(ROOT/'scripts/evaluate-macro-native-v325.py'),
        frozen_before_training=True, evaluation='All existing DEV lengths/cohorts plus fixed110 sampled and55 unique greedy cases,24 raw notes each. Compare each arm to same-seed frozen v324 parent; parent native reused, not new generation. No source DEV selection. TRAIN solo fit only, no new solo heldout quality claim.',
        acceptance='For both seeds: no regression in any DEV domain L1/L2/L16 pitch correct or NLL, or oldL16 cohort pitch correct, vs same-seed parent; sampled primary/short Same8/AB8 no worse than parent; greedy total Same8 strictly less than parent and AB8 no worse. Diagnostic thresholds, not listener/Mac/commercial acceptance. No automatic promotion even if passed.',
        installed=False)
    freeze(REPORT/'solo-role-v328-protocol.json',protocol)
    CACHE.mkdir(exist_ok=True)
    old_native=json.loads((REPORT/'macro-native-v325-evaluation.json').read_text())['results']
    results=[]
    for seed in (17,29):
        parent=next(r for r in runs if r['seed']==seed and r['label']!='diagnostic')
        pn=next(r for r in old_native if r['seed']==seed)
        for arm in ('control','solo'):
            label=f'{arm}-{seed}'
            path=REPORT/f'solo-role-v328-{label}.json'
            if path.exists():
                result=json.loads(path.read_text())
                assert result['protocol_sha256']==sha(REPORT/'solo-role-v328-protocol.json')
                results.append(result)
                continue
            model=new_model(vocab,parents[seed]);initial={k:v.clone() for k,v in model.state_dict().items()}
            batches=[b[arm] for b in draws[str(seed)]]
            def save(m,o,step,losses):
                save_file({k:v.contiguous() for k,v in m.state_dict().items()},str(CACHE/f'{label}-{step}.safetensors'))
                torch.save(dict(optimizer=o.state_dict(),rng=torch.get_rng_state(),step=step,losses=losses),CACHE/f'{label}-{step}-optimizer.pt')
                print('TRAIN',label,step,losses[-1],flush=True)
            opt,losses=run_train(model,combined,batches,seed,save)
            for name,p in model.named_parameters():
                if not p.requires_grad:assert torch.equal(p,initial[name]),name
            rng=torch.get_rng_state().clone()
            weights=CACHE/f'{label}-{STEPS}.safetensors';state=CACHE/f'{label}-{STEPS}-optimizer.pt'
            development=train.evaluate(model,records,tensors)
            model.eval();torch.set_num_threads(1)
            sample=[native.generate(model,c,vocab) for c in cases]
            greedy=[native.generate(model,c,vocab,'greedy') for c in unique]
            summaries=[]
            failures=[]
            for d in ('old','new'):
                for length in ('1','2','16'):
                    a,b=development[d][length],parent['development'][d][length]
                    if a['correct']<b['correct']:failures.append(f'{d}/L{length}/correct')
                    if a['pitch_nll']>b['pitch_nll']+1e-7:failures.append(f'{d}/L{length}/NLL')
            for kind,b in parent['development']['old']['16']['cohorts'].items():
                if development['old']['16']['cohorts'][kind]['correct']<b['correct']:failures.append('old/L16/'+kind)
            for mode,output in [('sample',sample),('greedy',greedy)]:
                for suite in ('primary80','short30'):
                    subset=[r for r in output if r['suite']==suite]
                    flags={k:sum(r['flags'][k] for r in subset) for k in ('same4','same8','alternating8')}
                    summaries.append(dict(mode=mode,suite=suite,n=len(subset),flags=flags))
                    parent_subset=[r for r in pn[mode] if r['suite']==suite]
                    if mode=='sample':
                        for k in ('same8','alternating8'):
                            if flags[k]>sum(r['flags'][k] for r in parent_subset):failures.append(suite+'/'+k)
            if sum(r['flags']['same8'] for r in greedy)>=sum(r['flags']['same8'] for r in pn['greedy']):failures.append('greedy/Same8_not_strictly_better')
            if sum(r['flags']['alternating8'] for r in greedy)>sum(r['flags']['alternating8'] for r in pn['greedy']):failures.append('greedy/AB8')
            # Exact replay of every update, final optimizer and RNG; no new candidate.
            torch.set_num_threads(4)
            replay=new_model(vocab,parents[seed]);ro,_=run_train(replay,combined,batches,seed,expected=losses)
            same_tree(replay.state_dict(),model.state_dict());same_tree(ro.state_dict(),opt.state_dict());assert torch.equal(torch.get_rng_state(),rng)
            archive=ARCHIVE/(label+'-model-and-optimizer.tar.gz')
            with tarfile.open(archive,'w:gz') as tar:
                tar.add(weights,arcname='model.safetensors');tar.add(state,arcname='optimizer.pt')
            result=dict(label=label,seed=seed,arm=arm,protocol_sha256=sha(REPORT/'solo-role-v328-protocol.json'),updates=STEPS,losses=losses,
                weights_sha256=sha(weights),optimizer_sha256=sha(state),archive_sha256=sha(archive),all_updates_replayed_exactly=True,
                development=development,sample=sample,greedy=greedy,summaries=summaries,failures=failures,passes_diagnostic_gates=not failures,installed=False)
            write(path,result);results.append(result);print('EVALUATED',label,summaries,'FAIL',failures,flush=True)
    write(REPORT/'solo-role-v328-training.json',dict(complete=True,actual_candidate_updates=4*STEPS,verification_replay_updates=4*STEPS,
        source_rows=len(rows),results=results,installed=False,musicality_verified=False))

if __name__=='__main__':main()
