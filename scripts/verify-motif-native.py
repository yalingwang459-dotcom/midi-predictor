#!/usr/bin/env python3
"""Exercise the real native JSON client against the actual resident model."""
import json,subprocess,sys,threading,time,statistics,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from training.desktop_service import make_server
from training.motif_note_backend import MotifNoteEngine
ROOT=Path(__file__).resolve().parent.parent

def main():
 torch.set_num_threads(1);engine=MotifNoteEngine();server=make_server(engine,54329);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();out=ROOT/'training/runs/motif-native-v57';out.mkdir(exist_ok=True)
 try:
  source=out/'source-project.json';fixture=json.loads((ROOT/'desktop/examples/live-melody-validation/melody-a-source.json').read_text());fixture['tracks'][0]['notes']=[dict(pitch=77,start_beat=0,duration_beats=1,velocity=80)];source.write_text(json.dumps(fixture,ensure_ascii=False,indent=2)+'\n');target=out/'accepted-project.json';binary=Path(sys.argv[1]);r=subprocess.run([str(binary),str(source),str(target),'motif'],capture_output=True,text=True,timeout=35)
  if r.returncode:raise RuntimeError(r.stderr)
  project=json.loads(source.read_text());track=project['tracks'][0];v=dict(task='next_note',note_model='interval',selected_track_id=track['id'],project=project);original=len(track['notes']);latencies=[]
  for i in range(24):
   req=urllib.request.Request('http://127.0.0.1:54329/continue',data=json.dumps(v).encode(),headers={'Content-Type':'application/json','X-Studio-Client':'native-v1'})
   start=time.perf_counter()
   with urllib.request.urlopen(req,timeout=10) as response:a=json.load(response)
   latencies.append(1000*(time.perf_counter()-start));assert len(a['notes'])==1 and a['model']['model']=='motif-plan-semi-markov-v1';track['notes'].extend(a['notes'])
  assert len(track['notes'])==original+24
  frozen=json.loads((ROOT/'training/reports/motif-posterior-v57-regression.json').read_text());expected=next(c['result']['events'] for c in frozen['runs'][0]['cases'] if c['id']=='cold:14:77');assert [n['pitch'] for n in track['notes'][-24:]]==[n[2] for n in expected]
  report=dict(native_client_output=r.stdout.strip(),http_accept_iterations=24,each_reply_exactly_one_note=True,prior_notes_preserved=True,matches_frozen_model_regression=True,accepted_project=str(target.relative_to(ROOT)),warm_loopback_http_median_ms=statistics.median(latencies),warm_loopback_http_p95_ms=sorted(latencies)[22],latency_scope='Linux cloud CPU single thread, complete loopback HTTP request with real weights; excludes100mseditor debounce/UIframe,not minimumMaccertification.',model=engine.info,installed_on_user_mac=False)
  (ROOT/'training/reports/motif-native-v57-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
 finally:server.shutdown();server.server_close()
if __name__=='__main__':main()
