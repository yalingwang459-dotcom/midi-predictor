"""Independent source-observer adjacency and quarter-time review, no model calls."""
import gzip,json,hashlib,tarfile,sys
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 pp=ROOT/'training/reports/studio-solo-flute-v239-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-solo-flute-v239.json';r=json.loads(rp.read_text());folder=ROOT/'training/research-archives/studio-solo-flute-v239';assert sha(pp)==r['protocol_sha256'];assert sha(folder/'candidates.json.gz')==r['candidate_sha256'];archive=folder/'source-observer-evidence.tar.gz';assert sha(archive)==r['source_archive_sha256'];lines=json.loads(gzip.decompress((folder/'candidates.json.gz').read_bytes()));targets=phases=0;source_counts=[]
 with tarfile.open(archive) as tar:
  for spec in p['sources']:
   for field in ('source','observer_file'):
    path=ROOT/spec[field];expected=spec['source_sha256'] if field=='source' else spec['observer_sha256'];assert sha(path)==expected;assert hashlib.sha256(tar.extractfile(spec[field]).read()).hexdigest()==expected
   raw=json.loads((ROOT/spec['observer_file']).read_text());events=raw['streams'][spec['selected_stream']];assert not any(e['kind']=='tie' for e in events);attacks={};ordinal=0
   for i,e in enumerate(events):
    if e['kind']=='note':attacks[i]=ordinal;ordinal+=1
   selected=[l for l in lines if l['work']==spec['work']];source_counts.append(dict(work=spec['work'],spans=len(selected),targets=sum(len(l['targets']) for l in selected),license=spec['license']))
   for l in selected:
    assert l['split']=='train_candidate' and l['group']==spec['work'] and l['source_edition_license']==spec['license'];ids=l['source_event_indices'];origin=Q(l['source_origin']);m=l['meter'];barlen=Q(m[0]*4,m[1]);assert len(ids)==len(l['notes'])==len(l['targets'])+1>=17
    for i,(source_index,n) in enumerate(zip(ids,l['notes'])):
     e=events[source_index];assert e['kind']=='note' and not e['is_grace'] and Q(e['grace_offset_quarters'])==0;assert n['pitch']==e['pitch_midi'];assert e['meter']==m and l['source_attack_indices'][i]==attacks[source_index];start=Q(e['onset_quarters'])-origin;dur=Q(e['duration_quarters']);assert n['start_beat']==float(start) and n['duration_beats']==float(start+dur)-float(start);assert start%barlen==Q(e['bar_position_quarters'])%barlen;phases+=1
    for i,t in enumerate(l['targets']):
     a=events[ids[i]];b=events[ids[i+1]];assert attacks[ids[i+1]]==attacks[ids[i]]+1;assert all(e['kind'] in ('rest','skip','multirest','articulation','slur') for e in events[ids[i]+1:ids[i+1]]);assert t['source_current_index']==i and t['source_target_index']==i+1;assert t['original_current_attack_index']==attacks[ids[i]] and t['original_target_attack_index']==attacks[ids[i+1]];assert t['pitch']==b['pitch_midi'] and t['pitch_interval']==b['pitch_midi']-a['pitch_midi'];assert Q(t['duration_quarters'])==Q(b['duration_quarters']);assert Q(t['onset_delta_quarters'])==Q(b['onset_quarters'])-Q(a['onset_quarters']);assert Q(t['silence_quarters'])==Q(b['onset_quarters'])-Q(a['onset_quarters'])-Q(a['duration_quarters'])>=0;targets+=1
 assert targets==r['targets']==913 and len(lines)==r['spans']==9;assert len({l['group'] for l in lines})==2;out=dict(complete=True,source_bytes_and_observer_archive_hashes_verified=True,adjacent_source_targets_independently_verified=targets,source_bar_phase_checks=phases,per_work=source_counts,source_raw_ties_absent_in_selected_streams=True,models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,music_quality_verified=False,limits='Independent replay of existing compiler observations, not a fresh compiler/edition ancestry audit or listening judgment. Only no-repeat selected streams; excluded movements remain same work, not future holdouts. BY-SAattribution remains; no production/commercial weight approval.')
 (ROOT/'training/reports/studio-solo-flute-v239-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
