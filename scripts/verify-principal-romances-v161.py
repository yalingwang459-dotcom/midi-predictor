#!/usr/bin/env python3
"""Independent raw source/header/include checks; no compilation or model query."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 path=ROOT/'training/reports/principal-romances-v161-inventory.json';r=json.loads(path.read_text());assert r['revision']=='2144afd6f52d56c5b6995b8b589ef1268b3139f0';count=0
 for w in r['works']:
  assert w['training_ready'] is False and w['models_queried']==w['optimizer_updates']==0;files={Path(f['local_path']).name:f for f in w['files']}
  for name,f in files.items():
   actual=(ROOT/f['local_path']).read_bytes();original=subprocess.check_output(['git','-C','/tmp/solo-score-mutopia','show',r['revision']+':'+f['repository_path']]);assert actual==original and hashlib.sha256(actual).hexdigest()==f['sha256'];count+=1
  principal=(ROOT/files['violinoprincipale.ly']['local_path']).read_text();master=next(name for name in files if name.startswith('Romanze_Opus'));text=(ROOT/files[master]['local_path']).read_text();assert w['role_evidence']==principal.splitlines()[:8];assert 'violinoprincipale' in text and 'Violino' in principal and 'principale.' in principal;assert re.search(r'copyright\s*=\s*"Public Domain"',text);assert len(re.findall(r'\\include\s+"',text))==9;assert w['split_assignment']=='UNASSIGNED_CANDIDATE'
 assert count==r['raw_files']==20 and not r['training_ready'] and not r['split_clearance_complete']
 out=dict(inventory_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),raw_git_files_bit_exact=count,work_headers_verified=2,principal_role_headers_verified=2,training_ready=False,models_queried=0,optimizer_updates=0,scope='Pinned source inventory evidence only; no performed-order/monophony/phrase or complete split clearance implied.')
 (ROOT/'training/reports/principal-romances-v161-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
