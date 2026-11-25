"""Read-only old/source/dev regression audit after intentional small-pool fitting."""
import json,gzip,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,prepare_line,source_scores,dev_scores,sha
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
from training.midi_observation import midi_note_history
from training.relative_midi_model import RelativeMidiModel

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/studio-repeat-fit-v277-retention.json';assert not rp.exists(),'Frozen retention audit';p=json.loads((ROOT/'training/reports/studio-repeat-fit-v277-protocol.json').read_text());r=json.loads((ROOT/'training/reports/studio-repeat-fit-v277.json').read_text());parent=json.loads((ROOT/'training/reports/studio-lieder-v276.json').read_text());v=p['vocab'];old,dev,_=load_candidates(ROOT);vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes()));new=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz').read_bytes()))
 for line in vocal+new:line['history']=midi_note_history(line['notes'],line['meter'])
 old_pool=old+admit_solo(ROOT)+admit_horn(ROOT)+vocal
 for line in old_pool+new+[dev]:prepare_line(line,v)
 runs=[]
 for run in r['runs']:
  path=ROOT/f"training/research-archives/studio-repeat-fit-v277/{run['arm']}-{run['seed']}-256.pt";assert sha(path)==run['checkpoint_sha256'];m=RelativeMidiModel(len(v['durations']),len(v['waits']),len(v['deltas']),True);m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();scores=dict(source=source_scores(m,old_pool),added_source=source_scores(m,new),development=dev_scores(m,dev));prior=next(x for x in parent['runs'] if x['seed']==run['seed'] and x['arm']=='expanded')['final'];runs.append(dict(seed=run['seed'],arm=run['arm'],parent=dict(source=prior['source'],added_source=prior['new_source'],development=prior['development']),after=scores));print(run['seed'],run['arm'],'old_pitch',prior['source']['pitch_accuracy'],'->',scores['source']['pitch_accuracy'],'added_pitch',prior['new_source']['pitch_accuracy'],'->',scores['added_source']['pitch_accuracy'],flush=True)
 rp.write_text(json.dumps(dict(complete=True,runs=runs,optimizer_updates=0,scope='Reused TRAINsource and119-note development regression, no fresh blind/listening approval. Source full-prefix metrics use established helper; differ from fixed16context overfit metric. All181fit contexts included in these pools, no transfer claim.',installed=False,music_quality_verified=False),indent=2)+'\n')
if __name__=='__main__':main()
