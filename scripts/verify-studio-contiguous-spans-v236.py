"""Independent source-event and adjacency/phase checks for new contiguous spans."""
import gzip,json,hashlib,sys,warnings,tarfile
from fractions import Fraction as Q
from pathlib import Path
from collections import defaultdict,Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from music21 import converter,stream,chord

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 folder=ROOT/'training/research-archives/studio-spans-v236';pp=ROOT/'training/reports/studio-spans-v236-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-spans-v236.json';r=json.loads(rp.read_text());assert sha(pp)==r['protocol_sha256'];assert sha(ROOT/'training/contiguous_score_spans.py')==p['reader_sha256'];assert sha(folder/'candidates.json.gz')==r['candidate_sha256'] and sha(folder/'source-traces.json.gz')==r['trace_sha256'];lines=json.loads(gzip.decompress((folder/'candidates.json.gz').read_bytes()));traces=json.loads(gzip.decompress((folder/'source-traces.json.gz').read_bytes()));lookup={t['trace_id']:t for t in traces};source_verified=0;target_verified=0;phase_verified=0;archive=ROOT/'training/research-archives/studio-quartets-v233/source-and-conversion-evidence.tar.gz';assert sha(archive)==p['source_archive_sha256']
 with tarfile.open(archive) as tar:
  for spec in p['scores']:
   path=ROOT/'training/source-candidates/studio-quartets-v233'/('sq'+spec['id']+'.mxl');record=next(x for x in r['results'] if x['id']==spec['id']);assert sha(path)==record['source_sha256'];assert hashlib.sha256(tar.extractfile(str(path.relative_to(ROOT))).read()).hexdigest()==sha(path)
   if not any(t['trace_id'].startswith(spec['id']+':') for t in traces):continue
   with warnings.catch_warnings():warnings.simplefilter('ignore');score=converter.parse(str(path.resolve()),forceSource=True)
   for pi,part in enumerate(score.parts):
    trace=lookup.get(spec['id']+':'+str(pi))
    if trace is None:continue
    assert trace['split']==spec['split'] and trace['group']==spec['group'];raw=[e for e in trace['raw_events'] if e['source_attack_index'] is not None];measures=list(part.getElementsByClass(stream.Measure));cursor=Q(measures[0].paddingLeft);index=0
    for mi,m in enumerate(measures):
     for n in m.recurse().notes:
      e=raw[index];assert e['source_attack_index']==index and e['source_measure']==mi;assert Q(e['onset'])==cursor+Q(n.getOffsetInHierarchy(m));assert Q(e['duration'])==Q(n.duration.quarterLength)
      if e['kind']=='note':assert not isinstance(n,chord.Chord) and not n.duration.isGrace and n.tie is None and e['pitch']==n.pitch.midi
      index+=1;source_verified+=1
     cursor+=Q(m.duration.quarterLength)
    assert index==len(raw)
 groups=defaultdict(set);full=defaultdict(list);denominators=Counter()
 for line in lines:
  trace=lookup[line['trace_id']];raw=trace['raw_events'];positions=line['source_raw_positions'];ids=line['source_attack_indices'];groups[line['group']].add(line['split']);assert line['split']==trace['split'] and line['group']==trace['group'];assert len(positions)==len(ids)==len(line['notes'])==len(line['targets'])+1>=17;origin=Q(line['source_origin']);m=line['meter'];barlen=Q(m[0]*4,m[1]);events=[raw[i] for i in positions]
  for i,(e,n) in enumerate(zip(events,line['notes'])):
   assert e['kind']=='note' and e['source_attack_index']==ids[i] and e['meter']==m;assert n['pitch']==e['pitch'];start=Q(e['onset'])-origin;assert n['start_beat']==float(start) and n['duration_beats']==float(start+Q(e['duration']))-float(start);assert start%barlen==Q(e['bar_phase']);phase_verified+=1
  for i,(a,b,t) in enumerate(zip(events,events[1:],line['targets'])):
   assert positions[i+1]==positions[i]+1 and ids[i+1]==ids[i]+1;assert t['original_current_attack_index']==ids[i] and t['original_target_attack_index']==ids[i+1];assert t['source_current_index']==i and t['source_target_index']==i+1;assert t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration']);assert Q(t['onset_delta_quarters'])==Q(b['onset'])-Q(a['onset']);assert Q(t['silence_quarters'])==Q(b['onset'])-Q(a['onset'])-Q(a['duration'])>=0;target_verified+=1
   for k in ['duration_quarters','onset_delta_quarters','silence_quarters']:denominators[Q(t[k]).denominator]+=1
  key=tuple((t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters'])),str(Q(t['silence_quarters']))) for t in line['targets']);full[key].append(dict(line=line['line'],split=line['split'],group=line['group']))
 assert all(len(s)==1 for s in groups.values());cross=[v for v in full.values() if len({x['split'] for x in v})>1];within=[v for v in full.values() if len(v)>1];out=dict(complete=True,report_sha256=sha(rp),original_source_attacks_independently_verified=source_verified,source_adjacent_targets_verified=target_verified,source_bar_phase_checks=phase_verified,work_split_disjoint=True,cross_split_whole_span_duplicates=cross,all_equivalent_span_clusters=within,timing_denominators=dict(denominators),source_archive_hash_verified=True,models_loaded=False,optimizer_updates=0,training_admitted=False,music_quality_verified=False,fresh_blind_certified=False,limitations='Independent source-note timing/type/adjacency arithmetic; not an independent MusicXML parser or aesthetic assessment. Work paths/legacy library exposure not exhaustive edition ancestry. Span boundaries are unsupported-event cuts, not phrase/end labels. No training admission before duplicate/lineage review.')
 (ROOT/'training/reports/studio-spans-v236-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ['all_equivalent_span_clusters','cross_split_whole_span_duplicates']},indent=2));print('CROSS_DUPLICATE_CLUSTERS',len(cross),'ALL_DUPLICATE_CLUSTERS',len(within),flush=True)
if __name__=='__main__':main()
