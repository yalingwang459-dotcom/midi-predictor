"""Verify optional melodic conditions through real weights, HTTP and native client."""
import argparse,copy,http.client,json,subprocess,sys,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.interval_note_backend import NoteEngines
from training.multitrack_backend import MultitrackEngine
from training.desktop_service import make_server
from training.melody_policy import horizontal_stats
p=argparse.ArgumentParser();p.add_argument('--legacy-weights',type=Path,required=True);p.add_argument('--native-client',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2)
engine=NoteEngines('/tmp/unused-policy-cache',legacy_loader=lambda:MultitrackEngine(a.legacy_weights/'config.json',a.legacy_weights/'model.safetensors','cpu'))
server=make_server(engine,54329);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
def request(value):
 c=http.client.HTTPConnection('127.0.0.1',54329,timeout=30);c.request('POST','/continue',json.dumps(value),{'Content-Type':'application/json','X-Studio-Client':'native-v1'})
 r=c.getresponse();data=json.loads(r.read());c.close();return r.status,data
checks=[]
try:
 project=dict(version=1,title='policy-check',chords='',tempo=80,numerator=4,denominator=4,bars=4,tonic=0,minor=False,
 tracks=[dict(id='m',name='melody',instrument='piano',role='melody',volume=.75,pan=0,mute=False,solo=False,
 notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate([72,71,70,69,68,67])])])
 before=copy.deepcopy(project);policy=dict(enabled=True,low=60,high=72,tonic=0,mode='major',horizontal=True,closing=False)
 with tempfile.TemporaryDirectory() as folder:
  folder=Path(folder);source=folder/'source.json';source.write_text(json.dumps(project));policy_file=folder/'policy.json';policy_file.write_text(json.dumps(policy))
  for choice in ['interval','legacy']:
   value=dict(task='next_note',note_model=choice,project=project,selected_track_id='m',reduce_repetition=False)
   status,raw=request(value);assert status==200,raw
   value['melody_policy']=policy;status,adjusted=request(value);assert status==200,adjusted
   assert raw['explanation']['pitch_candidates']==adjusted['explanation']['pitch_candidates']
   assert 60<=adjusted['notes'][0]['pitch']<=72 and adjusted['explanation']['melody_policy']['enabled']
   dest=folder/f'{choice}-accepted.json'
   proc=subprocess.run([str(a.native_client.resolve()),str(source),str(dest),choice,str(policy_file)],capture_output=True,text=True,timeout=40)
   assert proc.returncode==0,proc.stderr
   assert len(json.loads(dest.read_text())['tracks'][0]['notes'])==7 and project==before
   checks.append(dict(model=choice,raw_note=raw['notes'][0],adjusted_note=adjusted['notes'][0],explanation=adjusted['explanation']['melody_policy'],native_accept_save_undo_verified=True))
  value['melody_policy']=dict(enabled=True,low=80,high=60);assert request(value)[0]==422
  value['melody_policy']=dict(enabled=True,closing=True);assert request(value)[0]==422
  # Free-running feedback, not one-step teacher-forced accuracy. No aesthetic claim.
  rollouts=[]
  for enabled in [False,True]:
   seed=copy.deepcopy(project);seed['tracks'][0]['notes']=seed['tracks'][0]['notes'][:3]
   for i in range(24):
    status,r=request(dict(task='next_note',note_model='interval',project=seed,selected_track_id='m',melody_policy={**policy,'enabled':enabled},reduce_repetition=False))
    assert status==200,r
    seed['tracks'][0]['notes'].append(r['notes'][0])
   rollouts.append(dict(policy_enabled=enabled,pitches=[n['pitch'] for n in seed['tracks'][0]['notes']],stats=horizontal_stats([n['pitch'] for n in seed['tracks'][0]['notes']])))
 report=dict(scope='Linux CPU2, real weights/HTTP/native validator; not Mac GUI or music quality certification',checks=checks,invalid_policy_rejected=True,rollouts=rollouts,music_quality_verified=False)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
finally:server.shutdown();server.server_close();worker.join()
