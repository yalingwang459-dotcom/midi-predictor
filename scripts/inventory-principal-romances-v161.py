#!/usr/bin/env python3
"""Pinned raw source inventory only: explicit soloist role, no model/data admission."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=Path('/tmp/solo-score-mutopia');REV='2144afd6f52d56c5b6995b8b589ef1268b3139f0'
def git(*args):return subprocess.check_output(['git','-C',str(REPO),*args])
def main():
 assert git('rev-parse','HEAD').decode().strip()==REV
 base=ROOT/'training/source-candidates/principal-romances-v161';works=[]
 for opus in [40,50]:
  directory=f'ftp/BeethovenLv/O{opus}/Romanze_Opus{opus}/Romanze_Opus{opus}-lys';paths=git('ls-tree','-r','--name-only',REV,directory).decode().splitlines();assert len(paths)==10;files=[]
  for path in paths:
   raw=git('show',REV+':'+path);target=base/f'op{opus}'/'original'/Path(path).name;target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():assert target.read_bytes()==raw
   else:target.write_bytes(raw)
   files.append(dict(repository_path=path,local_path=str(target.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
  main=(base/f'op{opus}'/'original'/f'Romanze_Opus{opus}.ly').read_text();part=(base/f'op{opus}'/'original'/'violinoprincipale.ly').read_text();assert re.search(r'copyright\s*=\s*"Public Domain"',main);binding=re.findall(r'\\context\s+Staff\s*=\s*"([^"]+)"\s*\{\s*\\violinoprincipale\s*\}',main);assert len(binding)==1;assert re.search(r'\bviolinoprincipale\s*=\s*\{',part);assert '"principale."' in part
  includes=re.findall(r'\\include\s+"([^"]+)"',main);assert len(includes)==9 and set(includes)=={Path(p).name for p in paths if not p.endswith(f'/Romanze_Opus{opus}.ly')}
  works.append(dict(canonical_candidate_work=f'BeethovenLv:Op{opus}:all-arrangements',proposed_group='BeethovenLv:Romances:Op40-Op50:all-arrangements',split_assignment='UNASSIGNED_CANDIDATE',title=re.search(r'title\s*=\s*"([^"]+)"',main).group(1),declared_instruments='Violin, Orchestra',source_edition=re.search(r'source\s*=\s*"([^"]+)"',main).group(1),declared_license='Public Domain',license_scope='Literal score header/typesetter declaration retained, not a new legal/ML-rights determination.',files=files,principal_variable='violinoprincipale',score_staff_id=binding[0],role_evidence=part.splitlines()[:8],scope='Explicit principal soloist part, not an assertion that every note is a stand-alone lead melody or monophonic.',has_after_grace='\\afterGrace' in part,has_appoggiatura='\\appoggiatura' in part,raw_tie_marker_count=part.count('~'),training_ready=False,models_queried=0,optimizer_updates=0))
 # Guard only explicit aliases in the checked active metadata; full historical
 # canonical/split clearance is still a separate required admission step.
 metadata_paths=['training/reports/phrase-evidence-v147.json','training/reports/fresh-heldout-v112-sources.json'];checks=[]
 for path in metadata_paths:
  raw=(ROOT/path).read_bytes();normalized=re.sub('[^a-z0-9]','',raw.decode().lower());aliases=['beethovenlvop40','beethovenlvo40','beethovenop40','romanzeopus40','beethovenlvop50','beethovenlvo50','beethovenop50','romanzeopus50'];found=[a for a in aliases if a in normalized];assert not found;checks.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),exact_normalized_alias_matches=found))
 out=dict(date='2026-11-13',repository='MutopiaProject/MutopiaProject',revision=REV,works=works,raw_files=20,checked_active_metadata=checks,training_ready=False,split_clearance_complete=False,models_queried=0,optimizer_updates=0,installed=False,pending=['Complete historical canonical/split and edition clearance; keep all protected families untouched','Official version conversion and actual source note order/clock verification','Grace/tie/chord/voice and Solo/Tutti role semantics; do not take highest notes','Causal source-prefix targets and independent compiler/MIDI comparisons'],inventory_note='No Telemann solo Fantasias present in this pinned cache. Existing canonic-sonata paths are evaluation-reserved and not training candidates. New candidates are soloist-with-orchestra, not unaccompanied compositions.')
 (ROOT/'training/reports/principal-romances-v161-inventory.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n');print('INVENTORIED',len(works),'works',out['raw_files'],'raw files; NO TRAIN ADMISSION')
if __name__=='__main__':main()
