"""Real compact/legacy/compact model switching through HTTP and native acceptance."""
import argparse,copy,http.client,json,subprocess,sys,tempfile,threading,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.interval_note_backend import NoteEngines
from training.multitrack_backend import MultitrackEngine
from training.desktop_service import make_server
p=argparse.ArgumentParser();p.add_argument('--legacy-weights',type=Path,required=True);p.add_argument('--native-client',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2)
engine=NoteEngines('/tmp/unused-model-switch-cache',legacy_loader=lambda:MultitrackEngine(a.legacy_weights/'config.json',a.legacy_weights/'model.safetensors','cpu'))
server=make_server(engine,54329);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
checks=[]
def request(value):
 c=http.client.HTTPConnection('127.0.0.1',54329,timeout=15);started=time.perf_counter()
 c.request('POST','/continue',json.dumps(value),{'Content-Type':'application/json','X-Studio-Client':'native-v1'})
 r=c.getresponse();body=json.loads(r.read());c.close();return r.status,body,(time.perf_counter()-started)*1000
try:
 project=dict(version=1,title='native-model-switch',chords='',tempo=80,numerator=4,denominator=4,bars=4,tonic=0,minor=False,
  tracks=[dict(id='m',name='旋律',instrument='piano',role='melody',volume=.75,pan=0,mute=False,solo=False,
  notes=[dict(pitch=p,start_beat=i*.5,duration_beats=.5,velocity=80) for i,p in enumerate([60,64,67,64])])])
 with tempfile.TemporaryDirectory() as root:
  root=Path(root);source=root/'source.json';source.write_text(json.dumps(project));before=source.read_bytes()
  for i,choice in enumerate(['interval','legacy','interval']):
   accepted=root/f'accepted-{i}.json';started=time.perf_counter()
   proc=subprocess.run([str(a.native_client.resolve()),str(source),str(accepted),choice],capture_output=True,text=True,timeout=40)
   if proc.returncode:raise AssertionError(proc.stdout+proc.stderr)
   output=json.loads(accepted.read_text());assert len(output['tracks'][0]['notes'])==5
   assert output['tracks'][0]['notes'][:4]==project['tracks'][0]['notes'] and source.read_bytes()==before
   checks.append(dict(choice=choice,native_client=True,accept_save_undo_redo=True,original_unchanged=True,note=output['tracks'][0]['notes'][-1],wall_ms=(time.perf_counter()-started)*1000))
  timings=[]
  for i in range(25):
   value=dict(task='next_note',note_model='interval',project=project,selected_track_id='m',reduce_repetition=False)
   status,r,elapsed=request(value);assert status==200 and r['model']['model']=='interval-note-gru-v2' and len(r['notes'])==1
   timings.append(elapsed)
  # Check the actual default path with a 64-note source; the compact model bounds context to 16.
  longer=copy.deepcopy(project);longer['tracks'][0]['notes']=[dict(pitch=60+i%7,start_beat=i*.5,duration_beats=.5,velocity=80) for i in range(64)]
  status,r,elapsed=request(dict(task='next_note',project=longer,selected_track_id='m'))
  assert status==200 and r['context_notes']==16
  invalid=dict(task='next_note',note_model='not-a-model',project=project,selected_track_id='m');assert request(invalid)[0]==422
  c=http.client.HTTPConnection('127.0.0.1',54329);c.request('GET','/health');health=json.loads(c.getresponse().read());c.close()
  assert health['legacy_loaded'] and health['note_models']==['interval','legacy']
 report=dict(scope='Linux CPU2 threads; real verified models -> real loopback HTTP -> actual C++ AIClient/validation/accept/save/undo/redo. Not Mac GUI or MPS verification',
    checks=checks,compact_http_latency_ms=dict(samples=25,median=sorted(timings)[12],p95=sorted(timings)[23]),
    compact_64_source_notes=dict(context_notes=r['context_notes'],http_ms=elapsed),unknown_choice_rejected=True,
    performance_certified_on_m1=False,music_quality_verified=False)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
finally:server.shutdown();server.server_close();worker.join()
