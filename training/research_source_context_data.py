"""Immutable existing TRAIN pools plus v153 source-Voice admission for research."""
import gzip,hashlib,importlib.util,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,ROOT/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def prepare():
 rows,old,horn,val,complete,views,_,_,_,_,_,od,ow,hashes,purcell=module('continuation_data159','scripts/train-prefix-memory-v131.py').setup();path=ROOT/'training/research-archives/source-contexts-v153/candidates.json.gz';raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==json.loads((ROOT/'training/reports/source-contexts-v153.json').read_text())['archive_sha256'];start=len(rows)
 for item in json.loads(gzip.decompress(raw)):
  candidate=item['candidate'];events=candidate['contract']['raw_events'];groups=candidate['contract']['groups']
  for record in candidate['contexts']:
   if record['target'] is None:continue
   x=record['input'];t=record['target'];i=record['current_group'];end=Q(groups[i]['onset_quarters'])+Q(groups[i]['written_durations'][0]);at=Q(groups[i+1]['onset_quarters']);silences=[dict(role=e['kind'],pitch=None,written_duration_quarters=e['duration_quarters']) for e in events if e['kind'] in ('rest','skip','multirest') and end<=Q(e['onset_quarters'])<at and Q(e['duration_quarters'])>0];assert sum((Q(e['written_duration_quarters']) for e in silences),Q(0))==Q(t['wait_quarters']);rows.append(dict(canonical_work='BachJS:BWV1002',split_group='BachJS:BWV1002:all-editions',source_line=f"BWV1002:{item['movement']}:{item['source_voice_id']}",observed=x['observed'],target=dict(role='note',pitch=t['pitch'],written_duration_quarters=t['written_duration_quarters']),target_intervening_timing=silences,training_admitted=True));views.append(x['features'])
 added=list(range(start,len(rows)));assert len(added)==7077;pool=json.loads((ROOT/'training/reports/prefix-memory-v131-training.json').read_text())['protocol']['pool_indices'];nd=od+sorted({rows[i]['target']['written_duration_quarters'] for i in added}-set(od),key=Q);nw=ow+sorted({str(sum((Q(t['written_duration_quarters']) for t in rows[i]['target_intervening_timing']),Q(0))) for i in added}-set(ow),key=Q)
 return rows,views,dict(old=old,horn=horn,complete=complete,repeat=pool,purcell=purcell,added=added,validation=val),nd,nw,hashes,hashlib.sha256(raw).hexdigest()
