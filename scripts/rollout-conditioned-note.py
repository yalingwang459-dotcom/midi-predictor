"""Free-running diagnostics with supplied meter/signature; no harmony/phrase oracle."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.conditioned_note_model import ConditionedNoteModel
from training.interval_note_model import IntervalNoteModel,features
from training.score_conditions import UNKNOWN
from training.melody_policy import horizontal_stats
p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--baseline',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2);models=[]
for name,path,cls in [('clean-baseline',a.baseline,IntervalNoteModel),('score-conditioned',a.candidate,ConditionedNoteModel)]:
 m=cls();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model']);m.eval();models.append((name,m))
results=[]
for name,m in models:
 for prompt,pitches in [('chromatic-down',[72,71,70]),('motif',[60,64,67,64,60,64,67]),('same',[79,79])]:
  events=[(i*12,0,p,12,76) for i,p in enumerate(pitches)]
  with torch.inference_mode():
   for _ in range(24):
    inputs=torch.tensor([features(events)])
    if name=='score-conditioned':
     # Explicit diagnostic setting: no accidentals, 4/4. Major/minor and
     # phrase intent unknown. Conditions use generated past onsets only.
     conditions=[[8,0,14,e[0]%96,2,4096] for e in events[-16:]]
     c=torch.tensor([[UNKNOWN]*(16-len(conditions))+conditions]);outputs=m(inputs,c)
    else:outputs=m(inputs)
    pitch,gap,duration,velocity=outputs
    chosen=events[-1][2]+int(pitch.argmax())-127
    rest=int(gap[0,:49].argmax());length=1+int(duration[0,1:97].argmax());v=int(velocity.argmax())*8+4
    events.append((events[-1][0]+events[-1][3]+rest,0,chosen,length,v))
  results.append(dict(model=name,prompt=prompt,events=[list(e) for e in events],stats=horizontal_stats([e[2] for e in events])))
report=dict(scope='Deterministic single-note feedback, supplied 4/4 and no-accidental signature; no major/minor, chord, future onset or phrase-boundary oracle; no pitch penalties',
            results=results,installed_in_desktop=False,music_quality_verified=False)
a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
for r in results:print(r['model'],r['prompt'],r['stats'])
