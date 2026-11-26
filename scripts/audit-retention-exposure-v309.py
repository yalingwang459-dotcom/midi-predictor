"""Count actual fixed TRAIN draws, without model updates or changed sampling."""
import collections,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 old=json.loads((ROOT/'training/reports/replay-vocal-v305-features.json').read_text())['records'];new=json.loads((ROOT/'training/reports/context-length-v303-instrumental.json').read_text())['records']
 kinds={'old':{x['row']:x['kind'] for x in old if x['requested_length']==16},'new':{x['row']:x['kind'] for x in new if x['requested_length']==16 and x['split']=='train_Torinesi'}}
 r=json.loads((ROOT/'training/reports/replay-mixture-v306-training.json').read_text());out=[]
 for seed in (17,29):
  run=next(x for x in r['results'] if x['arm']=='old_replay' and x['seed']==seed);counts=collections.Counter();lengths=collections.Counter()
  for draw in run['row_draws']:
   for d,rows,ls in [('new',draw['common_new'],draw['length_common']),('old',draw['other'],draw['length_other'])]:
    for row,length in zip(rows,ls):
     kind=kinds[d][row];counts[kind]+=1
     if kind=='repeat_exit':lengths[str(length)]+=1
  assert sum(counts.values())==9600
  out.append(dict(seed=seed,source_fullhistory_classes=dict(counts),repeat_exit_by_requested_observed_length=dict(lengths),queries=9600))
 report=dict(complete=True,optimizer_updates=0,scope='Descriptive actual fixed TRAIN draws. Full-history classes need not be observable at lengths1/2; no reweighting or new training performed.',train_source_positions={d:dict(collections.Counter(k.values())) for d,k in kinds.items()},results=out)
 path=ROOT/'training/reports/retention-v309-train-exposure.json'
 if path.exists():assert json.loads(path.read_text())==report
 path.write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
