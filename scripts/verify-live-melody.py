"""Real inference validation; uploaded reference music and A-demo notes are never inputs."""
import sys,json,copy,http.client,threading,argparse,subprocess,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description='Real CPU model + HTTP + optional native client validation; no training/download')
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--native-client',type=Path)
parser.add_argument('--renderer',type=Path)
args=parser.parse_args()
import torch
torch.set_num_threads(4)
from training.multitrack_backend import MultitrackEngine
from training.desktop_service import make_server
root=ROOT;out=root/'desktop/examples/live-melody-validation';out.mkdir(exist_ok=True)
engine=MultitrackEngine(args.weights/'config.json',args.weights/'model.safetensors','cpu')
server=make_server(engine,54329 if args.native_client else 0);worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
results=[]
try:
 for case,pitches,times in [('melody-a',[60,64,67,65,64,62,60,67],[0,.75,1.5,2,3,4,5,6.5]),('melody-b',[65,68,72,70,68,67,65,72],[0,.5,1.75,2.5,3,4.5,5.5,7])]:
  notes=[dict(pitch=p,start_beat=t,duration_beats=.4 if i%2 else .65,velocity=78+i) for i,(p,t) in enumerate(zip(pitches,times))]
  project=dict(version=1,title=case,chords='',tempo=92,numerator=4,denominator=4,bars=2,tonic=0,minor=False,tracks=[dict(id='user-melody',name='用户旋律',instrument='piano',role='melody',volume=.75,pan=0,mute=False,solo=False,notes=notes)])
  before=copy.deepcopy(project);value=dict(project=project,selected_track_id='user-melody',task='arrange_melody',seed=47)
  connection=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=180)
  connection.request('POST','/continue',json.dumps(value),{'Content-Type':'application/json','X-Studio-Client':'native-v1'})
  response=connection.getresponse();result=json.loads(response.read());connection.close()
  print(case,response.status,result.get('error'),{t['instrument']:len(t['notes']) for t in result.get('tracks',[])},flush=True)
  assert response.status==200,result
  assert project==before and result['source_track_id']=='user-melody' and result['arrangement_mode']=='selected_melody_full_band'
  arranged=copy.deepcopy(project)
  for i,part in enumerate(result['tracks']):arranged['tracks'].append(dict(id=f'generated-{i}',mute=False,solo=False,**part))
  assert arranged['tracks'][0]==before['tracks'][0]
  (out/f'{case}-source.json').write_text(json.dumps(before,ensure_ascii=False,indent=2)+'\n')
  (out/f'{case}-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
  (out/f'{case}-project.json').write_text(json.dumps(arranged,ensure_ascii=False,indent=2)+'\n')
  results.append(result)
 assert results[0]['tracks']!=results[1]['tracks'],'changed melody did not alter accompaniment'
 proof=dict(http_statuses=[200,200],same_seed=47,input_melodies_differ=True,accompaniment_changed=True,original_tracks_unchanged=True,
    model=engine.info,platform='Linux CPU; not Mac MPS',music_quality_verified=False,native_client_verified=False)
 if args.native_client:
  subprocess.run([str(args.native_client),str(out/'melody-a-source.json'),str(out/'native-accepted-project.json')],check=True,timeout=180)
  accepted=out/'native-accepted-project.json'
  accepted.write_bytes(accepted.read_bytes().replace(b'\r\n',b'\n'))
  proof['native_client_verified']=True
 if args.renderer and args.native_client:
  with tempfile.TemporaryDirectory() as temporary:
   audio=Path(temporary)/'actual-native.wav'
   rendered=subprocess.run([str(args.renderer),str(out/'native-accepted-project.json'),str(root/'public/soundfonts/GeneralUser-GS.sf2'),str(audio),'1'],check=True,capture_output=True,text=True)
   proof['actual_native_pcm']=json.loads(rendered.stdout)
 (out/'verification.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
finally:server.shutdown();server.server_close();worker.join()
