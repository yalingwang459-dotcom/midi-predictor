"""Post-trial source composition only; never a target-based filtering rule."""
import json,sys
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.quartet_span_trial import admit_spans
from training.studio_task_learning import load_candidates,sha

def main():
 new,reserved=admit_spans(ROOT);old,dev,_=load_candidates(ROOT);parts=defaultdict(Counter);works=defaultdict(Counter)
 for line in new:
  part=line['trace_id'].rsplit(':',1)[1]
  for t in line['targets']:
   for c in (parts[part],works[line['work']]):c['positions']+=1;c['same_pitch']+=int(t['pitch_interval']==0)
 total=sum(c['positions'] for c in parts.values());same=sum(c['same_pitch'] for c in parts.values());oldn=sum(len(l['targets']) for l in old);oldr=sum(t['pitch_interval']==0 for l in old for t in l['targets']);out=dict(complete=True,data_sha256=sha(ROOT/'training/research-archives/studio-spans-v236/candidates.json.gz'),old_train=dict(positions=oldn,same_pitch=oldr,pool_repeat_fraction=oldr/oldn),new_train=dict(positions=total,same_pitch=same,pool_repeat_fraction=same/total,work_uniform_expected_repeat_fraction=sum(c['same_pitch']/c['positions'] for c in works.values())/len(works)),by_original_part_index={p:dict(c,pool_repeat_fraction=c['same_pitch']/c['positions']) for p,c in sorted(parts.items())},interpretation='More valid same-note targets are present in the quartet pool. Different staff roles matter; this is NOTproof of causation for model loops, not proof repeated bass/inner voices are bad music, and not permission to filter source targets by desired next pitch. Score part0is an original staff position, not a certified melody annotation. Pilot mixed-data sampling also halves old exposure per run. Each candidate saw only about24kdistinct new positions, not the full73kpool optimized exhaustively.',optimizer_updates=0,model_queries=0,reserved_model_queries=0,music_quality_verified=False)
 (ROOT/'training/reports/studio-expanded-spans-v237-source-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['new_train']))
if __name__=='__main__':main()
