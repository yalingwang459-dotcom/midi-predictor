"""Restore real64-note histories at every already-admitted instrumental TRAIN target, no repeat filter."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/instrumental-history-v388'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def freeze(p,x):
 if p.exists():assert json.loads(p.read_text())==x
 else:write(p,x)
def main():
 assert json.loads((R/'solo-expansion-v339-verification.json').read_text())['complete'];source=ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz';data=json.loads(gzip.decompress(source.read_bytes()));groups=collections.defaultdict(list)
 for j,x in enumerate(data):groups[x['group'],x['line']].append((j,x))
 protocol=dict(date='2026-11-28',implementation_sha256=sha(Path(__file__)),source_positions_sha256=sha(source),source_protocol_sha256=sha(R/'solo-expansion-v339-protocol.json'),source_verification_sha256=sha(R/'solo-expansion-v339-verification.json'),positions=19783,source_lines=80,source_groups=5,scope='Allalreadyadmitted339TRAINpositions,no repeat/future24 availability filter. Actualprevious<=64notes plus observed line-event count/elapsed rational time, target unchanged. No line stitching, DEV/reserved admission/new independent repertoire/commercial clearance. Observation contracts and personal source permissions inherited339. Repeat categories rederived with suffix>=2 rather than339>=3. Preparation only, no model loaded or updates.',optimizer_updates=0,installed=False);freeze(R/'instrumental-history-v388-protocol.json',protocol);rows=[];past=0
 for key,items in groups.items():
  items.sort(key=lambda z:z[1]['target_index']);assert [x['target_index'] for _,x in items]==list(range(1,len(items)+1));body=[items[0][1]['input'][0]]+[x['target'] for _,x in items];elapsed=Q(body[0]['duration_quarters']);run=1
  for index,x in items:
   j=x['target_index'];assert x['input']==body[max(0,j-16):j] and x['target']==body[j];h=body[max(0,j-64):j];kind=('repeat_continue' if body[j]['pitch']==body[j-1]['pitch'] else 'repeat_exit') if run>=2 else 'background';rows.append(dict(source_position=index,group=x['group'],line=x['line'],source_archive=x['source_archive'],license=x['license'],split='train',target_index=j,kind=kind,source339_kind=x['kind'],observed_note_count=j,observed_elapsed_quarters=str(elapsed),repeat_suffix_notes=run,input=h,target=x['target']));past+=len(h);elapsed+=Q(body[j]['wait_quarters'])+Q(body[j]['duration_quarters']);run=run+1 if body[j]['pitch']==body[j-1]['pitch'] else 1
 rows.sort(key=lambda x:x['source_position']);assert len(rows)==19783 and [x['source_position'] for x in rows]==list(range(19783));A.mkdir(exist_ok=True);path=A/'rows.json.gz';payload=gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0)
 if path.exists():assert path.read_bytes()==payload
 else:path.write_bytes(payload)
 write(R/'instrumental-history-v388-preparation.json',dict(complete=True,protocol_sha256=sha(R/'instrumental-history-v388-protocol.json'),archive=path.name,sha256=sha(path),positions=len(rows),source_lines=len(groups),source_groups=len({x['group'] for x in rows}),actual_input_notes=past,longer_than16=sum(x['observed_note_count']>16 for x in rows),at_least64=sum(x['observed_note_count']>=64 for x in rows),target_kinds=dict(collections.Counter(x['kind'] for x in rows)),max_observed_note_count=max(x['observed_note_count'] for x in rows),max_repeat_suffix=max(x['repeat_suffix_notes'] for x in rows),optimizer_updates=0,installed=False))
if __name__=='__main__':main()
