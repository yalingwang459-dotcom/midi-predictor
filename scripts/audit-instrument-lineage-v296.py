"""Broad finite local source-container audit; unsupported evidence remains explicit."""
import collections,gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
def signature(ns):
 p0,t0,_=ns[0];return tuple((p-p0,t-t0,d) for p,t,d in ns)
def main():
 candidate=ROOT/'training/research-archives/rolla-v295/segmented-candidates.json.gz';ss=load(candidate);query=collections.defaultdict(list)
 for s in ss:
  ns=[(n['pitch'],F(n['onset_tick'],s['ticks_per_quarter']),F(n['duration_tick'],s['ticks_per_quarter'])) for n in s['notes']]
  for i in range(len(ns)-15):query[signature(ns[i:i+16])].append(dict(segment=s['segment'],offset=i,group=s['group']))
 files=set((ROOT/'training/source-candidates').rglob('*.json'))
 for pattern in ('*/candidates.json.gz','*/candidate-segments.json.gz','*/all-source-contexts.json.gz'):files.update((ROOT/'training/research-archives').glob(pattern))
 files.update([ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz',ROOT/'training/research-archives/rieding-v293/candidate-events.json.gz']);files=sorted(p for p in files if '/rolla-' not in str(p))
 protected=json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups'];protocol=dict(date='2026-11-26',candidate_sha256=sha(candidate),files=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in files],protected_groups=protected,method='Search exact transposition-normalized16-note onset/duration signatures. Float quarter times rationalized to denominator<=9600 for index only. Recognize native rectangle note lists and strict mono rational raw events; do not alter source. Read protected source evidence only to screen overlap, never load/query a model or adapt on protected notes.',limits='Finite local recognized-container index; missing/unrecognized/polyphonic/grace containers excluded and reported. Not complete historical aliases/editions/near-duplicates, not Lakh pretraining clearance.',models_loaded=False,optimizer_updates=0)
 (ROOT/'training/reports/instrument-lineage-v296-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');perfile=[];hits=[];seenhits=set();groups=collections.Counter();containers=0;windows=0
 for p in files:
  stats=collections.Counter();groupname=str(p.relative_to(ROOT));matches_before=len(hits)
  def visit(obj,group=groupname,tpb=None):
   nonlocal containers,windows
   if isinstance(obj,dict):
    group=obj.get('group',obj.get('split_group',obj.get('canonical_work',obj.get('work',group))));group=str(group);tpb=obj.get('ticks_per_quarter',obj.get('ticks_per_beat',tpb))
    for key,value in obj.items():
     if isinstance(value,(list,dict)):visit(value,group,tpb)
   elif isinstance(obj,list):
    if not obj:return
    first=obj[0];ns=None
    if isinstance(first,dict) and {'pitch','start_beat','duration_beats'}<=first.keys():
     stats['rectangle_containers']+=1
     try:ns=[(int(n['pitch']),F(str(n['start_beat'])).limit_denominator(9600),F(str(n['duration_beats'])).limit_denominator(9600)) for n in obj]
     except (KeyError,ValueError,TypeError):stats['unsupported_note_container']+=1;return
    elif isinstance(first,dict) and {'pitch','onset_tick','duration_tick'}<=first.keys():
     stats['tick_containers']+=1
     if not tpb:stats['missing_tick_scale']+=1;return
     ns=[(int(n['pitch']),F(n['onset_tick'],tpb),F(n['duration_tick'],tpb)) for n in obj]
    elif isinstance(first,dict) and {'kind','onset_quarters','duration_quarters'}<=first.keys():
     stats['rational_event_containers']+=1;ns=[]
     for n in obj:
      if n.get('kind')=='rest':continue
      if n.get('kind')!='note' or n.get('is_grace') or n.get('pitch_midi') is None:stats['unsupported_raw_container']+=1;return
      ns.append((int(n['pitch_midi']),F(n['onset_quarters']),F(n['duration_quarters'])))
    if ns is not None:
     if len(ns)<16:stats['short_container']+=1;return
     if any(d<=0 for _,t,d in ns) or any(b[1]<a[1]+a[2] for a,b in zip(ns,ns[1:])):stats['nonmono_or_nonpositive_container']+=1;return
     stats['indexed_containers']+=1;groups[group]+=1;containers+=1
     for i in range(len(ns)-15):
      windows+=1;sig=signature(ns[i:i+16])
      if sig not in query:continue
      sigsha=hashlib.sha256(repr(sig).encode()).hexdigest();key=(str(p.relative_to(ROOT)),group,sigsha)
      if key in seenhits:continue
      seenhits.add(key);hits.append(dict(path=str(p.relative_to(ROOT)),historical_group=group,signature_sha256=sigsha,candidate_windows=query[sig]))
     return
    for value in obj:
     if isinstance(value,(list,dict)):visit(value,group,tpb)
  try:visit(load(p))
  except (ValueError,KeyError,TypeError,ZeroDivisionError) as ex:stats['file_parse_or_schema_error']+=1;stats['error_type']=type(ex).__name__
  perfile.append(dict(path=str(p.relative_to(ROOT)),stats=dict(stats),new_match_records=len(hits)-matches_before))
 blocked=sorted({w['group'] for h in hits for w in h['candidate_windows']});disposition=[]
 for group in sorted({s['group'] for s in ss}):
  selected=[s for s in ss if s['group']==group];disposition.append(dict(group=group,segments=len(selected),notes=sum(len(s['notes']) for s in selected),historical_pattern_hit=group in blocked,status='quarantine_whole_collection' if group in blocked else 'no_match_in_recognized_finite_index_NOT_final_clearance'))
 out=dict(complete=True,source_files=len(files),recognized_containers=containers,windows_scanned=windows,indexed_groups=sorted(groups),protected_exact_group_names_represented=sorted(set(protected)&set(groups)),protected_exact_group_names_not_represented=sorted(set(protected)-set(groups)),hits=hits,group_disposition=disposition,per_file=perfile,scope=protocol['limits'],training_admitted=False,independent_final_holdout=False,models_loaded=False,optimizer_updates=0,installed=False)
 assert any(h['historical_group']=='SittH:Op32:complete-collection-all-editions' for h in hits),'Lost known positive control'
 (ROOT/'training/reports/instrument-lineage-v296.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('indexed_groups','hits','per_file')},indent=2));print('distinct source/pattern match records',len(hits))
if __name__=='__main__':main()
