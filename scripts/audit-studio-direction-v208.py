#!/usr/bin/env python3
"""Direction calibration under genuine short MIDI histories, no weights changed."""
import json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.repertoire_midi_trial import admit_repertoire
from training.relative_midi_model import RelativeMidiModel
from training.batched_midi_queries import prepare_history,query_histories
from training.midi_observation import midi_note_history,runtime_window_notes

def main():
 torch.set_num_threads(1);old,dev,_=load_candidates(ROOT);new,_=admit_repertoire(ROOT);v=json.loads((ROOT/'training/reports/studio-mixture-v207-protocol.json').read_text())['vocab'];cache={};models=[]
 specs=[(17,'old_only','studio-repertoire-v206'),(29,'old_only','studio-repertoire-v206'),(17,'expanded','studio-repertoire-v206'),(29,'expanded','studio-repertoire-v206'),(17,'ratio_10','studio-mixture-v207'),(29,'ratio_10','studio-mixture-v207'),(17,'ratio_25','studio-mixture-v207'),(29,'ratio_25','studio-mixture-v207')]
 candidate='--candidate' in sys.argv
 if candidate:specs=[(17,'ranked','studio-ranking-v209'),(29,'ranked','studio-ranking-v209')]
 for seed,arm,folder in specs:
  path=ROOT/f'training/research-archives/{folder}/{arm}-{seed}-512.pt';model=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval();summaries=[]
  with torch.no_grad():
   for split,lines in [('old_train',old),('new_train',new),('development',[dev])]:
    for length in (4,8):
     stats={};requests=[]
     for li,line in enumerate(lines):
      for i,t in enumerate(line['targets']):
       key=(split,li,i,length)
       if key not in cache:
        notes,_=runtime_window_notes(line['notes'],i,length,line['meter']);cache[key]=prepare_history(midi_note_history(notes,line['meter']))
       pitches=line['notes'][max(0,i-length+1):i+1];delta=[b['pitch']-a['pitch'] for a,b in zip(pitches,pitches[1:])];sign=((delta[-1]>0)-(delta[-1]<0)) if delta else 0;run=0
       if sign:
        for d in reversed(delta):
         if ((d>0)-(d<0))!=sign:break
         run+=1
       bin_name='unknown_or_repeat' if not run else 'run_1_2' if run<3 else 'run_3_5' if run<6 else 'run_6plus';requests.append((key,t['pitch_interval'],sign,bin_name))
     for start in range(0,len(requests),128):
      batch=requests[start:start+128];z=query_histories(model,[cache[k] for k,_,_,_ in batch])[0];prob=z.softmax(-1);direction=torch.stack((prob[:,:127].sum(-1),prob[:,127],prob[:,128:].sum(-1)),dim=1);pred=z.argmax(-1)-127
      for row,(_,truth,previous,bin_name) in enumerate(batch):
       s=stats.setdefault(bin_name,dict(positions=0,source_continue=0,source_turn=0,source_repeat=0,pitch_correct=0,direction_mass_correct=0,pitch_mode_direction_correct=0,mode_direction_disagreement=0,predicted_continue=0,predicted_turn=0,continue_probability_sum=0.,direction_nll_sum=0.));target=1+((truth>0)-(truth<0));p=int(pred[row]);ps=(p>0)-(p<0);ds=int(direction[row].argmax())-1;s['positions']+=1;s['pitch_correct']+=int(p==truth);s['direction_mass_correct']+=int(ds==target-1);s['pitch_mode_direction_correct']+=int(ps==target-1);s['mode_direction_disagreement']+=int(ds!=ps);s['direction_nll_sum']+=float(-direction[row,target].clamp_min(1e-30).log())
       if previous:
        ts=(truth>0)-(truth<0);s['source_continue']+=int(ts==previous);s['source_turn']+=int(ts==-previous);s['source_repeat']+=int(ts==0);s['predicted_continue']+=int(ps==previous);s['predicted_turn']+=int(ps==-previous);s['continue_probability_sum']+=float(direction[row,previous+1])
     summaries.append(dict(split=split,history_length=length,bins=stats))
  models.append(dict(seed=seed,arm=arm,folder=folder,checkpoint_sha256=sha(path),summaries=summaries));print('AUDITED',seed,arm,flush=True)
 out=dict(new_optimizer_updates=0,models=models,reserved_model_queries=0,scope='Genuine source next-direction and pitch calibration, not musical/aesthetic labels. Histories4/8and lines are correlated; summaries are position-weighted rather than the training work sampler. Historical development reused. Direction mass decision is diagnostic only: runtime still uses the original pitch argmax, with no reranking or forced turns. Arban remains excluded.');(ROOT/('training/reports/studio-ranking-v209-direction-audit.json' if candidate else 'training/reports/studio-direction-v208-audit.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
