"""Re-read eligible source parts, verify exact-quarter targets and frozen work split."""
import gzip,json,hashlib,tarfile,sys,warnings
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from music21 import converter
from training.rational_score_part import read_part

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def token(line):return tuple((t['pitch_interval'],t['duration_quarters'],t['onset_delta_quarters'],t['silence_quarters']) for t in line['targets'])
def main():
 pp=ROOT/'training/reports/studio-score-parts-v235-protocol.json';p=json.loads(pp.read_text());rp=ROOT/'training/reports/studio-score-parts-v235.json';r=json.loads(rp.read_text());cp=ROOT/'training/research-archives/studio-score-parts-v235/candidates.json.gz';roster=json.loads((ROOT/'training/reports/studio-quartets-v233-protocol.json').read_text());old=json.loads((ROOT/'training/reports/studio-quartets-v233.json').read_text());assert sha(pp)==r['protocol_sha256'] and sha(cp)==r['candidate_sha256'];assert p['scores']==roster['scores'];assert p['sources_archive_sha256']==old['archive_sha256'];archive=ROOT/'training/research-archives/studio-quartets-v233/source-and-conversion-evidence.tar.gz';assert sha(archive)==old['archive_sha256'];lines=json.loads(gzip.decompress(cp.read_bytes()));by_group={}
 for line in lines:
  assert line['group']==line['work'];by_group.setdefault(line['group'],set()).add(line['split']);assert line['source_edition_license']=='CC0-1.0';assert len(line['notes'])==len(line['source_rational_events'])==len(line['targets'])+1
 assert all(len(s)==1 for s in by_group.values());targets=0;readbacks=[]
 with tarfile.open(archive) as tar:
  for spec in p['scores']:
   path=ROOT/'training/source-candidates/studio-quartets-v233'/('sq'+spec['id']+'.mxl');record=next(x for x in r['results'] if x['id']==spec['id']);assert sha(path)==record['source_sha256'];assert hashlib.sha256(tar.extractfile(str(path.relative_to(ROOT))).read()).hexdigest()==sha(path);selected=[l for l in lines if l['group']==spec['group']]
   if not selected:continue
   with warnings.catch_warnings():warnings.simplefilter('ignore');score=converter.parse(str(path.resolve()),forceSource=True)
   for line in selected:
    assert line['split']==spec['split'];source=read_part(score.parts[line['source_part_index']]);expected=[dict(pitch=e['pitch'],onset=str(e['onset']),duration=str(e['duration'])) for e in source['events']];assert expected==line['source_rational_events'];assert source['navigation_plan']==line['source_navigation_plan'];assert source['pickup_padding']==line['source_pickup_padding'];assert source['meter']==line['meter'];assert source['source_time_signatures']==line['source_time_signatures']
    for i,(a,b,t) in enumerate(zip(expected,expected[1:],line['targets'])):
     assert t['source_current_index']==i and t['source_target_index']==i+1 and t['pitch']==b['pitch'] and t['pitch_interval']==b['pitch']-a['pitch'];assert Q(t['duration_quarters'])==Q(b['duration']);assert Q(t['onset_delta_quarters'])==Q(b['onset'])-Q(a['onset']);assert Q(t['silence_quarters'])==max(Q(0),Q(b['onset'])-Q(a['onset'])-Q(a['duration']));targets+=1
    readbacks.append(line['line'])
 train=[l for l in lines if l['split']=='train_candidate'];reserved=[l for l in lines if l['split']=='reserved_candidate'];cross=[[a['line'],b['line']] for a in train for b in reserved if token(a)==token(b)];assert not cross
 out=dict(complete=True,report_sha256=sha(rp),source_reader_sha256=sha(ROOT/'training/rational_score_part.py'),preparer_sha256=sha(ROOT/'scripts/prepare-studio-score-parts-v235.py'),source_archive_hash_and_all16original_score_bytes_verified=True,source_part_readbacks=readbacks,exact_source_successor_targets_verified=targets,work_splits_disjoint=True,whole_line_cross_split_duplicates=cross,source_symbolic_time_max_denominator=max((Q(e[k]).denominator for l in lines for e in l['source_rational_events'] for k in ['onset','duration']),default=0),models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,limitations='Repeated original-source reader, not an independent MusicXML interpreter. Independent arithmetic validates target labels; current work grouping is path-based and alternate editions still need review. Full native MIDI import and solo-melody/music-quality certification are not claimed.')
 (ROOT/'training/reports/studio-score-parts-v235-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='source_part_readbacks'},indent=2))
if __name__=='__main__':main()
