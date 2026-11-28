"""Check all target/past events directly against original candidate source notes and timing."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=json.loads((R/'instrumental-history-v388-protocol.json').read_text());prep=json.loads((R/'instrumental-history-v388-preparation.json').read_text());original=json.loads((R/'solo-expansion-v339-protocol.json').read_text());assert p['implementation_sha256']==sha(ROOT/'scripts/prepare-instrumental-history-v388.py') and p['source_protocol_sha256']==sha(R/'solo-expansion-v339-protocol.json') and p['source_verification_sha256']==sha(R/'solo-expansion-v339-verification.json') and prep['protocol_sha256']==sha(R/'instrumental-history-v388-protocol.json');source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';assert sha(source)==p['source_positions_sha256'];positions=json.loads(gzip.decompress(source.read_bytes()));sources={}
 for item in original['sources']:
  path=ROOT/item['path'];assert sha(path)==item['sha256']
  for line in json.loads(gzip.decompress(path.read_bytes())):
   if line['group'] in original['groups']:key=(item['path'],line['group'],line['line']);assert key not in sources;sources[key]=line
 bank={}
 for key,line in sources.items():
  notes=[];elapsed=[];runs=[];total=Q(0);run=0
  for j,n in enumerate(line['notes']):
   t=line['targets'][j-1] if j else None;duration=str(Q(str(n['duration_beats'])).limit_denominator(15360)) if j==0 else str(Q(t['duration_quarters']));wait='0' if j==0 else str(Q(t['silence_quarters']));event=dict(pitch=n['pitch'],velocity=n['velocity'],duration_quarters=duration,wait_quarters=wait);notes.append(event);run=run+1 if j and n['pitch']==line['notes'][j-1]['pitch'] else 1;runs.append(run);total+=Q(duration)+(Q(wait) if j else 0);elapsed.append(str(total))
  bank[key]=(notes,elapsed,runs,line['source_edition_license'])
 path=ROOT/'training/research-archives/instrumental-history-v388'/prep['archive'];assert sha(path)==prep['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));notes_checked=0;protected=set(json.loads((R/'studio-midi-task-v196.json').read_text())['protected_groups']);assert set(original['groups']).isdisjoint(protected)
 for i,row in enumerate(rows):
  assert row['source_position']==i and row['split']=='train' and row['group'] in original['groups'];o=positions[i];assert row['target']==o['target'] and row['input'][-16:]==o['input'] and row['source339_kind']==o['kind'];notes,elapsed,runs,license=bank[row['source_archive'],row['group'],row['line']];j=row['target_index'];assert j==o['target_index'] and row['input']==notes[max(0,j-64):j] and row['target']==notes[j] and row['observed_note_count']==j and row['observed_elapsed_quarters']==elapsed[j-1] and row['repeat_suffix_notes']==runs[j-1] and row['license']==license;kind=('repeat_continue' if notes[j]['pitch']==notes[j-1]['pitch'] else 'repeat_exit') if runs[j-1]>=2 else 'background';assert row['kind']==kind;notes_checked+=len(row['input'])+1
 assert len(rows)==19783 and len({(x['group'],x['line']) for x in rows})==80;out=dict(complete=True,optimizer_updates=0,implementation_sha256=sha(Path(__file__)),preparation_sha256=sha(R/'instrumental-history-v388-preparation.json'),positions=19783,source_lines=80,source_groups=5,all_actual_targets_and_past_events_verified_against_source=notes_checked,all_observed_counts_and_elapsed_times_verified=True,all_original16_inputs_and_targets_exact=True,no_repeat_or_future_availability_filter=True,no_new_split_or_repertoire_claim=True,installed=False);(R/'instrumental-history-v388-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',notes_checked)
if __name__=='__main__':main()
