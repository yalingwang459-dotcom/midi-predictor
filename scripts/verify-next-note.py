"""Real resident checkpoint -> loopback HTTP audit. No download or training."""
import argparse,copy,http.client,json,sys,threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.multitrack_backend import MultitrackEngine
from training.desktop_service import make_server
p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();torch.set_num_threads(4)
engine=MultitrackEngine(a.weights/'config.json',a.weights/'model.safetensors','cpu')
server=make_server(engine,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
checks=[]
def request(value):
 c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=15)
 c.request('POST','/continue',json.dumps(value),{'Content-Type':'application/json','X-Studio-Client':'native-v1'})
 response=c.getresponse();result=json.loads(response.read());c.close();return response.status,result
try:
 for name,pitches,reduce in [('one',[79],True),('two_raw',[79,79],False),('two_adjusted',[79,79],True),('varied',[60,64,67,65,64,62],True),('context_64',[60+i%7 for i in range(64)],True)]:
  project=dict(version=1,tempo=80,numerator=4,denominator=4,tracks=[dict(id='melody',instrument='piano',role='melody',notes=[dict(pitch=n,start_beat=i*.5,duration_beats=.5,velocity=80) for i,n in enumerate(pitches)])])
  before=copy.deepcopy(project);value=dict(task='next_note',project=project,selected_track_id='melody',reduce_repetition=reduce)
  calls=[];original=engine.model.forward_token
  def counted(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
  engine.model.forward_token=counted
  status,result=request(value);engine.model.forward_token=original
  assert status==200,result
  assert len(calls)==8 and len(result['notes'])==1 and project==before
  note=result['notes'][0];explanation=result['explanation'];rank=explanation['ranked_candidates']
  assert note['start_beat']>=len(pitches)*.5 and note['start_beat']<=len(pitches)*.5+2 and 0<note['duration_beats']<=4
  assert rank[0]['pitch']==note['pitch'] and all(x['weight']>=y['weight'] for x,y in zip(rank,rank[1:]))
  checks.append(dict(case=name,status=status,decode_steps=len(calls),note=note,request_ms=result['request_ms'],repetition=explanation['repetition']))
  if name=='two_raw':raw=explanation['pitch_candidates']
  if name=='two_adjusted':assert raw==explanation['pitch_candidates']
 invalid=copy.deepcopy(value);invalid['reduce_repetition']='yes';assert request(invalid)[0]==422
 invalid=copy.deepcopy(value);invalid['project']['tracks'][0]['notes']=[];assert request(invalid)[0]==422
 report=dict(scope='Linux CPU 4 threads, real verified weights and HTTP; no Mac GUI/audio device/MPS certification',
             checks=checks,invalid_options_rejected=True,empty_track_rejected=True,originals_unchanged=True,
             eight_decode_steps_exactly_one_note=True,performance_certified=False,music_quality_verified=False)
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))
finally:server.shutdown();server.server_close();thread.join()
