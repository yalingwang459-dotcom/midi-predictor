"""Distinguish repeated-pattern start from threshold-completion history length."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/context-clock-v313-audit.json';r=json.loads(path.read_text());clocks={x['name']:x['first_onset_delta_seconds'] for x in r['initial_clock_inventory']};rows=[]
 for row in r['loop_chronology']:
  width=4 if row['kind']=='same4' else 8;start=row['history_notes_before_completing_pattern']-(width-1);rows.append(dict(**row,history_notes_before_pattern_start=start,starts_at_history16_or_less=start<=16,initial_onset_delta_seconds=clocks[row['name']]))
 same=[x for x in rows if x['kind']=='same8'];out=dict(complete=True,optimizer_updates=0,new_sampled_notes=0,input_audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),same8=dict(n=len(same),starts_at_history16_or_less=sum(x['starts_at_history16_or_less'] for x in same),completes_at_history16_or_less=sum(x['within_training_max16'] for x in same),initial_clock_zero=sum(x['initial_onset_delta_seconds']==0 for x in same)),patterns=rows,scope='Threshold completion after16 does not mean the pattern began after16. Generated-note patterns only, matching historical flag scope.')
 assert out['same8']==dict(n=4,starts_at_history16_or_less=3,completes_at_history16_or_less=0,initial_clock_zero=4)
 (ROOT/'training/reports/context-clock-v313-loop-starts.json').write_text(json.dumps(out,indent=2)+'\n');print(out['same8'])
if __name__=='__main__':main()
