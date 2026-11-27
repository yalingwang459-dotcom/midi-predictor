"""Independently verify prefix-inclusive F5 traces and selected native regeneration."""
import gzip,hashlib,importlib.util,json,sys,tarfile
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('audit',ROOT/'scripts/audit-f5-visible-v341.py');a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
vp=importlib.util.spec_from_file_location('verifier',ROOT/'scripts/verify-solo-expansion-v340.py');v=importlib.util.module_from_spec(vp);vp.loader.exec_module(v)
from training.wide_note_model_v336 import WideNoteModel
from training.studio_task_learning import flags

def main():
 p=json.loads((a.t.R/'F5-visible-v341-protocol.json').read_text());r=json.loads((a.t.R/'F5-visible-v341-audit.json').read_text())
 assert a.t.c.t.b.t.role.sha(ROOT/'scripts/audit-f5-visible-v341.py')==p['implementation_sha256'] and a.t.c.t.b.t.role.sha(ROOT/'scripts/train-solo-expansion-v340.py')==p['source_implementation_sha256']
 path=a.t.A/'F5-visible-v341-traces.json.gz';assert a.t.c.t.b.t.role.sha(path)==r['trace_sha256'];traces=json.loads(gzip.decompress(path.read_bytes()));cases={c['name']:c for c in p['cases']};vocab=json.loads((a.t.DATA/'train-vocabulary.json').read_text());pairs=regenerated=0;torch.set_num_threads(1)
 for result in r['results']:
  label=result['label'];model_label,phase=label.rsplit('-',1);model_report=json.loads((a.t.R/f'solo-expansion-v340-{model_label}.json').read_text());archive=a.t.A/model_report['archive'];assert a.t.c.t.b.t.role.sha(archive)==result['model_archive_sha256']==model_report['archive_sha256']
  with tarfile.open(archive) as tar:state=load(tar.extractfile('initial.safetensors' if phase=='initial' else 'model.safetensors').read())
  model=WideNoteModel(len(vocab['duration_quarters']),len(vocab['wait_quarters']),256);model.load_state_dict(state,strict=True);model.eval()
  summary={}
  for policy,rows in traces[label].items():
   assert len(rows)==(12 if policy=='sample' else 6)
   for row in rows:
    prefix=[77]*(len(cases[row['name']]['events'])//2);pitches=[n['on']['pitch'] for n in row['pairs']]
    assert row['flags']==flags(pitches) and row['visible']==v.independent_visible(prefix,pitches) and len(pitches)==24
    for pair in row['pairs']:
     on,off=pair['on'],pair['off'];assert on['pitch']==off['pitch'] and 0<=on['pitch']<128 and on['inst']==off['inst']==1 and on['time']>=0 and off['time']>0 and on['vel']==80 and off['vel']==0;pairs+=1
   summary[policy]=dict(n=len(rows),generated_same8=sum(x['flags']['same8'] for x in rows),visible_same8=sum(x['visible']['same8_touching_generated'] for x in rows),visible_same24=sum(x['visible']['same24_touching_generated'] for x in rows),max_visible_same=max(x['visible']['longest_same_run_touching_generated'] for x in rows))
   selected=['F5-prefix4-stream17','F5-prefix24-stream29' if policy=='sample' else 'F5-prefix24-stream17']
   for name in selected:
    observed=next(x for x in rows if x['name']==name);assert a.t.attach(a.t.c.t.b.t.generate(model,cases[name],vocab,policy),cases[name])==observed;regenerated+=24
  assert summary==result['summaries']
 assert pairs==2592 and regenerated==576
 out=dict(complete=True,optimizer_updates=0,all_visible_and_generated_flags_independently_verified=True,pairs_structurally_checked=pairs,selected_pairs_regenerated_exact=regenerated,other_pairs_not_independently_regenerated=True,
  scope='No synthetic successor labels or model updates. Longest31visible run in expanded17greedy includes24 supplied notes plus7 new notes, not31newgeneratednotes. A supplied24run alone does not count unless generation extends it.',installed=False)
 a.t.c.t.b.t.role.write(a.t.R/'F5-visible-v341-verification.json',out);print(out)
if __name__=='__main__':main()
