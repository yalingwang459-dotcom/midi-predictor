#!/usr/bin/env python3
"""Verify source evidence, exact MIDI targets, and cross-split overlap candidates."""
import gzip,hashlib,json,sys,tarfile
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.score_reference import read_monophonic_midi
from training.midi_observation import midi_note_history

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tokens(line):return [(t['pitch_interval'],str(Q(t['duration_quarters'])),str(Q(t['onset_delta_quarters'])),str(Q(t['silence_quarters']))) for t in line['targets']]
def fingerprint(line):return hashlib.sha256(json.dumps(tokens(line),separators=(',',':')).encode()).hexdigest()
def main():
 folder=ROOT/'training/research-archives/studio-repertoire-v205';rp=ROOT/'training/reports/studio-repertoire-v205.json';r=json.loads(rp.read_text());pp=ROOT/'training/reports/studio-repertoire-v205-protocol.json';p=json.loads(pp.read_text());cp=folder/'candidates.json.gz';archive=folder/'source-and-compiler-evidence.tar.gz';assert r['complete'] and sha(pp)==r['protocol_sha256'] and sha(cp)==r['candidate_sha256'] and sha(archive)==r['archive_sha256'];lines=json.loads(gzip.decompress(cp.read_bytes()));assert len(lines)==60;lookup={result['sha256']:result for s in r['sources'] for result in s['results'] if result['eligible']};verified=0
 with tarfile.open(archive) as f:
  archived=set(f.getnames())
  for s in r['sources']:
   for file in s['files']:
    name=file['local_path'];assert name in archived;data=f.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==file['source_sha256'];assert sha(ROOT/name)==file['source_sha256']
  for line in lines:
   item=lookup[line['source_MIDI_sha256']];name=item['file'];data=f.extractfile(name).read();assert hashlib.sha256(data).hexdigest()==line['source_MIDI_sha256'];m=read_monophonic_midi(ROOT/name);assert all(x['tick']==0 for x in m['meters']);assert len(m['notes'])==len(line['notes'])==len(line['targets'])+1;tpb=m['ticks_per_quarter'];assert midi_note_history(line['notes'],line['meter'])==line['history']
   for i,(a,b,t) in enumerate(zip(m['notes'],m['notes'][1:],line['targets'])):
    assert t['source_current_index']==i and t['source_target_index']==i+1 and t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration_tick'],tpb);assert Q(t['onset_delta_quarters'])==Q(b['onset_tick']-a['onset_tick'],tpb);assert Q(t['silence_quarters'])==Q(max(0,b['onset_tick']-a['onset_tick']-a['duration_tick']),tpb);verified+=1
 train=[l for l in lines if l['split']=='train_candidate'];reserved=[l for l in lines if l['split']=='reserved_candidate'];assert {l['group'] for l in train}.isdisjoint(l['group'] for l in reserved);assert not {l['group'] for l in lines}&set(p['protected_existing_groups']);old=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-midi-v196/candidates.json.gz').read_bytes()));oldtrain=[l for l in old if l['split']=='train_candidate'];olddev=[l for l in old if l['split']=='development']
 allsets={'new_train':train,'new_reserved':reserved,'old_train':oldtrain,'old_development':olddev};full=defaultdict(list);windows=defaultdict(list)
 for split,ls in allsets.items():
  for line in ls:
   full[fingerprint(line)].append(dict(split=split,line=line['line']))
   sequence=tokens(line)
   for i in range(len(sequence)-15):windows[tuple(sequence[i:i+16])].append((split,line['line'],i))
 crossfull=[matches for matches in full.values() if len({m['split'] for m in matches})>1];within_reserved=[matches for matches in full.values() if len([m for m in matches if m['split']=='new_reserved'])>1];crosswindows=[]
 for key,matches in windows.items():
  sets={m[0] for m in matches};cross=bool((sets&{'new_train','old_train'}) and (sets&{'new_reserved','old_development'}))
  if cross:crosswindows.append(dict(tokens=[list(t) for t in key],matches=[dict(split=a,line=b,target_offset=c) for a,b,c in matches]))
 assert not crossfull,'Exact cross-split transposition-invariant whole-line duplicate requires resolution'
 out=dict(verified_exact_targets=verified,source_files_and_compiler_MIDI_hashes_verified=True,archive_sha256=sha(archive),group_disjoint=True,cross_split_whole_line_duplicates=crossfull,within_reserved_equivalent_whole_line_clusters=within_reserved,reserved_distinct_whole_line_fingerprints=len({fingerprint(l) for l in reserved}),cross_train_reserved_16transition_pattern_candidates=crosswindows,training_ready=False,optimizer_updates=0,models_loaded=False,music_quality_verified=False,scope='16transition+rhythm/rest matching is a descriptive overlap screen, not a legal/aesthetic threshold or proof of family separation. Whole collection grouping and exact whole-line fingerprint disjointness verified against current MIDI pool. Older archival corpora and protected score-only sets not exhaustively checked. Admission remains pending; source lineage and repertoire suitability require review.')
 (ROOT/'training/reports/studio-repertoire-v205-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('Verified targets',verified,'cross-patterns',len(crosswindows),'distinct reserved fingerprints',out['reserved_distinct_whole_line_fingerprints'])
if __name__=='__main__':main()
