"""Read primary-source metadata only; never import remote code or download/model weights."""
import concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];A=ROOT/'training/research-archives/public-baselines-v391';R=ROOT/'training/reports'
REPOS=['SkyTNT/midi-model','Intelligent-Instruments-Lab/noto']
def fetch(url):
 req=urllib.request.Request(url,headers={'User-Agent':'midi-research-source-review','Accept':'application/vnd.github+json'})
 with urllib.request.urlopen(req,timeout=20) as r:return r.read(2500000)
def inspect(repo):
 result=dict(repository=repo,files=[],errors=[],pinned_commit=False);revision='main';paths=['README.md','LICENSE']
 try:
  commit=json.loads(fetch('https://api.github.com/repos/'+repo+'/commits/main'));revision=commit['sha'];result['revision']=revision;result['pinned_commit']=True;tree=json.loads(fetch('https://api.github.com/repos/'+repo+'/git/trees/'+revision+'?recursive=1'));paths=[x['path'] for x in tree['tree'] if x['type']=='blob'];result['candidate_paths']=[p for p in paths if any(k in p.lower() for k in ('model','config','tokenizer','license'))][:100]
 except Exception as e:result['errors'].append(dict(stage='commit/tree API',error=type(e).__name__+': '+str(e)));result['revision']=None;result['branch_snapshot_only']='main; no commit ID resolved'
 folder=A/repo.replace('/','__');folder.mkdir(parents=True,exist_ok=True)
 names=[p for p in paths if p in ('README.md','LICENSE','LICENSE.txt','LICENSE.md','model.py','midi_model.py','noto.py','src/noto/model.py','noto/model.py','config.json')]
 for name in names:
  try:
   url='https://raw.githubusercontent.com/'+repo+'/'+revision+'/'+name;body=fetch(url);local=folder/name.replace('/','__');local.write_bytes(body);result['files'].append(dict(path=name,url=url,archive=str(local.relative_to(ROOT)),sha256=hashlib.sha256(body).hexdigest(),bytes=len(body)))
  except Exception as e:result['errors'].append(dict(path=name,error=type(e).__name__+': '+str(e)))
 return result

def main():
 A.mkdir(parents=True,exist_ok=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(inspect,REPOS))
 report=dict(complete=True,optimizer_updates=0,weights_downloaded=False,remote_code_executed=False,installed=False,date='2026-11-29',implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),results=results,limitations=['HuggingFace model search API request returned proxy tunnel403; no weights/config there retrieved.','Commit/tree API unavailable may leave only a hashed moving-branch documentation snapshot; see per-repo status. Repository documentation/code license is not proof of checkpoint/dataset commercial permissions.','No inference latency/Mac/musicality measurement; primary-source feasibility evidence only.'])
 (R/'public-baselines-v391-inventory.json').write_text(json.dumps(report,indent=2)+'\n')
 for x in results:print(json.dumps(x,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
