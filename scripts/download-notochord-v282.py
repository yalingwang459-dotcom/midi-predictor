"""Download public checkpoint into external research cache, never import or execute it."""
import urllib.request,hashlib,json,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];CACHE=Path('/workspace/pretrained-model-cache/notochord-v282');URL='https://github.com/Intelligent-Instruments-Lab/iil-python-tools/releases/download/notochord-v0.4.0/notochord_lakh_50G_deep.pt';SIZE=213035415

def main():
 CACHE.mkdir(parents=True,exist_ok=True);dest=CACHE/'notochord_lakh_50G_deep.pt';rp=ROOT/'training/reports/notochord-v282-download.json'
 if dest.exists() and rp.exists():
  report=json.loads(rp.read_text());assert dest.stat().st_size==SIZE and hashlib.sha256(dest.read_bytes()).hexdigest()==report['sha256'];print('Verified cached checkpoint;0network bytes');return
 tmp=dest.with_suffix('.download');h=hashlib.sha256();n=0;start=time.perf_counter();next_progress=16*1024**2
 request=urllib.request.Request(URL,headers={'User-Agent':'midi-research-checkpoint-audit'})
 with urllib.request.urlopen(request,timeout=30) as response,tmp.open('wb') as f:
  assert response.status==200 and int(response.headers['Content-Length'])==SIZE,'Unexpected asset metadata'
  while True:
   block=response.read(1024**2)
   if not block:break
   n+=len(block);assert n<=SIZE,'Unexpected oversized response';h.update(block);f.write(block)
   if n>=next_progress:print('DOWNLOADED',n,'/',SIZE,flush=True);next_progress+=16*1024**2
 assert n==SIZE;tmp.replace(dest);report=dict(public_url=URL,bytes=n,sha256=h.hexdigest(),local_cache=str(dest),download_seconds=time.perf_counter()-start,digest_provenance='Self-computed pinned artifact digest; not publisher-signed or independently authenticated checksum.',publisher_digest_verified=False,weights_license_verified=False,unsafe_deserialization_used=False,model_executed=False,optimizer_updates=0,installed=False)
 rp.write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE',n,h.hexdigest(),flush=True)
if __name__=='__main__':main()
