"""Independent saved-pattern counts and selected fresh-rollout regeneration."""
import gzip,hashlib,importlib.util,json,sys,tarfile,itertools
from pathlib import Path
import torch
from safetensors.torch import load
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('audit368',ROOT/'scripts/audit-preference-rollouts-v368.py');n=importlib.util.module_from_spec(sp);sp.loader.exec_module(n)
from training.forecast_fusion_v363 import make

def main():
 torch.set_num_threads(1);report=json.loads((n.n.R/'preference-rollouts-v368-audit.json').read_text());assert report['implementation_sha256']==n.n.sha(ROOT/'scripts/audit-preference-rollouts-v368.py');assert report['source_training_summary_sha256']==n.n.sha(n.n.R/'trajectory-preference-v367-training.json');path=n.s.A/'pairs.json.gz';assert n.n.sha(path)==report['pair_sha256'];pairs=json.loads(gzip.decompress(path.read_bytes()));vocab=json.loads((n.n.p.p.n.e.DATA/'train-vocabulary.json').read_text());checked=regen=0
 for item in report['results']:
  path=n.A/item['archive'];assert n.n.sha(path)==item['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));assert len(rows)==item['TRAIN_queries']==77;flags=[];changed=[]
  for j,(r,p) in enumerate(zip(rows,pairs)):
   assert r['pair_index']==j and r['id']==p['id'] and r['source_position']==p['source_position'] and r['group']==p['group'];assert r['old_pitches']==[x['pitch'] for x in p['negative']];ps=[x['on']['pitch'] for x in r['new_trace']['pairs']];assert len(ps)==24;longest=max(len(list(g)) for _,g in itertools.groupby(ps));same=longest>=16;ab=any(ps[k]!=ps[k+1] and all(ps[t]==ps[t-2] for t in range(k+2,k+16)) for k in range(9));assert r['new_pattern']==dict(same16=same,alternating16=ab,longest_same=longest);assert r['same_pitch_trajectory']==(ps==r['old_pitches']);flags.append((same,ab));changed.append(not r['same_pitch_trajectory'])
   for z in r['new_trace']['pairs']:
    a,b=z['on'],z['off'];assert a['inst']==b['inst']==1 and a['pitch']==b['pitch'] and 0<=a['pitch']<128 and 0<a['vel']<=127 and b['vel']==0 and a['time']>=0 and b['time']>0;checked+=1
  assert item['fresh_same16']==sum(a for a,b in flags) and item['fresh_AB16']==sum(b for a,b in flags) and item['fresh_any_loop']==sum(a or b for a,b in flags) and item['fresh_loop_changed_from_mined_negative']==sum((a or b) and c for (a,b),c in zip(flags,changed)) and item['unchanged_pitch_trajectory']==sum(not x for x in changed)
  source=json.loads((n.n.R/f"trajectory-preference-v367-{item['label']}.json").read_text());path=n.n.A/source['archive'];assert n.n.sha(path)==source['archive_sha256']
  with tarfile.open(path) as tf:m=make(vocab,load(tf.extractfile('model.safetensors').read()),source['seed'],'forecast')
  m.eval();ids=sorted({0,76,next((j for j,(a,b) in enumerate(flags) if a or b),0)})
  for j in ids:assert n.n.p.p.n.generate(m,n.s.p.old.case(pairs[j]['prefix'],pairs[j]['id']),vocab,'greedy',24)==rows[j]['new_trace'];regen+=24
  references=json.loads((n.n.A/f"reference-{source['seed']}.json").read_text());margin=sum(((r['fixed_positive_loglikelihood']-r['fixed_negative_loglikelihood'])-(ref[0]-ref[1]))/24 for r,ref in zip(rows,references))/77;assert abs(margin-item['TRAIN_relative_margin'])<1e-5;print('VERIFIED_AUDIT',item['label'],flush=True)
 n.n.write(n.n.R/'preference-rollouts-v368-verification.json',dict(complete=True,optimizer_updates=0,all_saved_pattern_and_physics_pairs_checked=checked,selected_fresh_pairs_regenerated_exact=regen,all_four_summaries_independently_recounted=True,relative_margin_reconstructed_tolerance=1e-5,not_fresh_DEV_or_music_acceptance=True,installed=False))
if __name__=='__main__':main()
