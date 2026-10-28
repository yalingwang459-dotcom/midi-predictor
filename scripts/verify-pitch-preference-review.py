#!/usr/bin/env python3
"""Artifact checks only; no human-rating simulation or training."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np

def main():
 root=Path(__file__).resolve().parent.parent;out=root/'training/runs/pitch-preference-v43';private=json.loads((out/'private-manifest.json').read_text());old=json.loads((root/'training/reports/listening-validation-v40-key.json').read_text());page=(root/'training/review/listening-v43.html').read_text()
 assert len(private['cases'])==6 and len({c['composition'] for c in private['cases']})==6
 assert not ({c['composition'] for c in private['cases']}&{c['composition'] for c in old['cases']})
 assert [c['phase'] for c in private['cases']]==['fit']*3+['gate']*3
 assert page.count('data:audio/mpeg;base64,')==12 and "schema:'midi-listening-v43'" in page and "['A','B','C']" not in page
 js=out/'review-syntax-check.js';js.write_text(re.search(r'<script>(.*?)</script>',page,re.S).group(1));subprocess.run(['node','--check',str(js)],check=True)
 qa=[]
 for c in private['cases']:
  a,b=c['candidates'];assert a['events'][:8]==b['events'][:8]==c['prefix']
  assert [[n[i] for i in (0,1,3,4)] for n in a['events']]==[[n[i] for i in (0,1,3,4)] for n in b['events']]
  lengths=[]
  for letter in 'AB':
   p=out/f"{c['id']}-{letter}.mp3"
   raw=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(p),'-f','f32le','-ac','1','-ar','22050','pipe:1'],check=True,capture_output=True).stdout
   pcm=np.frombuffer(raw,dtype='<f4');assert len(pcm)>=5.5*22050 and np.isfinite(pcm).all() and np.mean(pcm*pcm)>1e-9 and np.max(np.abs(pcm))<.99
   qa.append(dict(file=p.name,seconds=len(pcm)/22050,peak=float(np.max(np.abs(pcm))),sha256=hashlib.sha256(p.read_bytes()).hexdigest()));lengths.append(len(pcm))
  assert lengths[0]==lengths[1]
 report=dict(groups=6,clips=12,composition_disjoint_from_v40=True,fit_compositions=3,gate_compositions=3,pairs_have_identical_prefix_and_rhythm_and_velocity=True,audio_qa=qa,html_sha256=hashlib.sha256(page.encode()).hexdigest(),javascript_syntax='passed;real-browser interaction not tested',human_labels='pending',optimizer_updates=0,installed_in_desktop=False,music_quality_verified=False)
 (root/'training/reports/pitch-preference-v43-status.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(dict(duration_range_seconds=[min(x['seconds'] for x in qa),max(x['seconds'] for x in qa)],max_decoded_peak=max(x['peak'] for x in qa),html_mb=len(page.encode())/1e6),indent=2))
if __name__=='__main__':main()
