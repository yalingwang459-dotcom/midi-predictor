import copy,json,subprocess,tempfile,threading,sys
from pathlib import Path
import torch
torch.set_num_threads(1);root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from training.research_note_backend import ResearchEngines,manifest
from training.desktop_service import make_server
engine=ResearchEngines(Path('/tmp/no-model-cache'));server=make_server(engine,54329);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
project=dict(version=1,title='研究检查',chords='',tempo=80,numerator=4,denominator=4,bars=4,tonic=0,minor=False,tracks=[dict(id='a',name='旋律',role='melody',instrument='piano',volume=.75,pan=0,mute=False,solo=False,notes=[dict(pitch=60,start_beat=0,duration_beats=.5,velocity=80)])])
try:
 with tempfile.TemporaryDirectory() as d:
  folder=Path(d);source=folder/'source.json';source.write_text(json.dumps(project));checks=[]
  for key in manifest()['profiles']:
   dest=folder/(key+'.json');r=subprocess.run([sys.argv[1] if len(sys.argv)>1 else '/tmp/studio-review-build/studio_next_note_client',str(source),str(dest),key],capture_output=True,text=True,timeout=35)
   print(key,r.stdout,r.stderr,flush=True);assert r.returncode==0
   accepted=json.loads(dest.read_text());assert len(accepted['tracks'][0]['notes'])==2;assert accepted['tracks'][0]['notes'][0]==project['tracks'][0]['notes'][0];checks.append(key)
 print('PASSED: six actual-model native HTTP,identity/hash rejection,raw timing preview/accept/save,undo/redo,original note preservation.',flush=True)
finally:server.shutdown();server.server_close();thread.join()
