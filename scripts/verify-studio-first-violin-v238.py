"""Verify original XML staff identity, matched source sampler and fixed trial outcomes."""
import io,json,gzip,sys,tarfile,hashlib,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter,defaultdict
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import sha,load_candidates,make_vocab,prepare_line,source_scores,dev_scores,sketch_rollouts,LENGTHS
from training.quartet_span_trial import admit_spans
from training.repertoire_midi_trial import expand_parent_heads
from training.relative_midi_model import RelativeMidiModel
from training.studio_training_gate import evaluate_gate

def main():
 torch.set_num_threads(1);folder=ROOT/'training/research-archives/studio-first-violin-v238';pp=ROOT/'training/reports/studio-first-violin-v238-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-first-violin-v238.json').read_text());assert r['complete'] and sha(pp)==r['protocol_sha256'];assert sha(folder/'recoverable-v238.tar.gz')==r['archive_sha256'];ctrlpath=ROOT/'training/reports/studio-expanded-spans-v237.json';assert sha(ctrlpath)==p['control_report_sha256'];controls=json.loads(ctrlpath.read_text());old,dev,_=load_candidates(ROOT);allnew,reserved=admit_spans(ROOT);new=[l for l in allnew if l['trace_id'].endswith(':0')];assert [l['line'] for l in new]==p['selected_train_lines'];assert len(new)==369 and sum(len(l['targets']) for l in new)==20426;oldv=json.loads((ROOT/'training/reports/studio-relative-v203-protocol.json').read_text())['vocab'];v=p['vocab'];assert make_vocab(oldv,old+allnew)==v;assert v==json.loads((ROOT/'training/reports/studio-expanded-spans-v237-protocol.json').read_text())['vocab']
 source=json.loads((ROOT/'training/reports/studio-spans-v236.json').read_text());assert sha(ROOT/'training/reports/studio-spans-v236.json')==p['source_part_metadata_sha256'];xmlnames=[]
 for entry in source['results']:
  if entry['split']!='train_candidate':continue
  path=ROOT/'training/source-candidates/studio-quartets-v233'/('sq'+entry['id']+'.mxl');assert sha(path)==entry['source_sha256']
  with zipfile.ZipFile(path) as z:
   container=ET.fromstring(z.read('META-INF/container.xml'));rootfile=next(e.attrib['full-path'] for e in container.iter() if e.tag.split('}')[-1]=='rootfile');xml=ET.fromstring(z.read(rootfile));parts=xml.findall('./part-list/score-part');assert len(parts)==4 and parts[0].findtext('part-name')=='Violin 1';xmlnames.append(dict(score=entry['id'],source_part_id=parts[0].attrib['id'],name=parts[0].findtext('part-name')))
 for line in old+allnew+[dev]:prepare_line(line,v)
 og=defaultdict(list);ngroups=defaultdict(list)
 for i,l in enumerate(old):og[l['work']].append(i)
 for i,l in enumerate(new):ngroups[l['work']].append(i)
 cases=json.loads((ROOT/'training/reports/studio-input-v195-protocol.json').read_text())['prefixes'];verified=[];control_selected=[]
 with tarfile.open(folder/'recoverable-v238.tar.gz') as f:
  for seed in p['seeds']:
   data=f.extractfile(f'parent-{seed}.pt').read();assert hashlib.sha256(data).hexdigest()==p['parents'][str(seed)];parent=torch.load(io.BytesIO(data),weights_only=False)['model'];run=next(x for x in r['runs'] if x['seed']==seed);data=f.extractfile(f'first_violin-{seed}-1024.pt').read();assert hashlib.sha256(data).hexdigest()==run['checkpoint_sha256'];ck=torch.load(io.BytesIO(data),weights_only=False);assert ck['updates']==1024 and ck['protocol_sha256']==sha(pp);assert all(int(s['step'])==1024 for s in ck['optimizer']['state'].values());g=torch.Generator().manual_seed(201000+seed);ng=torch.Generator().manual_seed(237000+seed);exposures=Counter();unique=set();works=sorted(ngroups)
   for step in range(1024):
    for work in sorted(og):
     choices=og[work];li=choices[int(torch.randint(len(choices),(1,),generator=g))];torch.randint(len(old[li]['targets']),(12,),generator=g);torch.randint(len(LENGTHS),(12,),generator=g)
    for slot in range(30):
     work=works[int(torch.randint(len(works),(1,),generator=ng))];choices=ngroups[work];sizes=[len(new[i]['targets']) for i in choices];position=int(torch.randint(sum(sizes),(1,),generator=ng));offset=0
     for li,size in zip(choices,sizes):
      if position<offset+size:index=position-offset;break
      offset+=size
     torch.randint(len(LENGTHS),(1,),generator=ng);assert new[li]['trace_id'].endswith(':0') and new[li]['split']=='train_candidate';exposures[work]+=1;unique.add((li,index))
   assert torch.equal(g.get_state(),ck['generator']) and torch.equal(ng.get_state(),ck['new_generator']);assert sum(exposures.values())==30720
   m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(ck['model']);m.eval();assert source_scores(m,old)==run['final']['source'];assert source_scores(m,allnew)==run['final']['new_source'];assert source_scores(m,new)==run['final']['selected_source'];assert dev_scores(m,dev)==run['final']['development'];assert sketch_rollouts(m,cases,v)==run['final']['sketches'];m.load_state_dict(expand_parent_heads(parent,oldv,v));assert sketch_rollouts(m,cases,v)==run['initial']['sketches'];verified.append(dict(seed=seed,optimizer_updates=1024,old_training_queries=30720,selected_training_queries=30720,selected_unique_source_positions=len(unique),work_exposures=dict(exposures)))
   a=next(x for x in controls['runs'] if x['seed']==seed and x['arm']=='expanded');oldcontrol=next(x for x in controls['runs'] if x['seed']==seed and x['arm']=='old_only');expected=dict(seed=seed,matched=evaluate_gate(a,run,p['gates']),old_only=evaluate_gate(oldcontrol,run,p['gates']),parent=evaluate_gate(dict(final=run['initial']),run,p['gates']),no_direction_or_constant_interval=all(not(x['same_direction12'] or x['constant_interval8']) for x in run['final']['sketches']),new_source_gain=run['final']['new_source']['pitch_accuracy']-a['final']['new_source']['pitch_accuracy']);assert expected==next(x for x in r['per_seed'] if x['seed']==seed);assert a['initial']['sketches']==run['initial']['sketches']
   for control in (a,oldcontrol):
    path=ROOT/f"training/research-archives/studio-expanded-spans-v237/{control['arm']}-{seed}-1024.pt";assert sha(path)==control['checkpoint_sha256'];m.load_state_dict(torch.load(path,weights_only=False)['model']);control_selected.append(dict(seed=seed,arm=control['arm'],selected_source=source_scores(m,new)))
 accepted=all(x['matched']['pilot_effective'] and x['old_only']['pilot_effective'] and x['parent']['pilot_effective'] and x['no_direction_or_constant_interval'] for x in r['per_seed']);assert accepted==r['pilot_screen_passed'];assert r['new_optimizer_updates']==2048 and r['reserved_model_queries']==0;out=dict(complete=True,original_XML_first_staff_names_verified=xmlnames,matched_TRAIN_vocabulary_verified=True,archive_parent_optimizer_hashes_and_steps_verified=True,independent_source_sampler_replay=True,runs=verified,control_selected_source_diagnostics=control_selected,pilot_screen_passed=accepted,reserved_model_queries=0,music_quality_verified=False,promoted=False,installed=False);(ROOT/'training/reports/studio-first-violin-v238-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
