"""Exercise actual native client against real local transcription and prediction."""
import argparse,subprocess,tempfile,threading
from pathlib import Path
import torch
from training.desktop_service import make_server
from training.research_note_backend import ResearchEngines
from training.test_audio_melody import write_fixture
p=argparse.ArgumentParser();p.add_argument('client');args=p.parse_args()
torch.set_num_threads(1)
engine=ResearchEngines(Path('/tmp/studio-audio-native-cache'))
server=make_server(engine,54329);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
 with tempfile.TemporaryDirectory() as folder:
  audio=Path(folder)/'输入.wav';write_fixture(audio)
  subprocess.run([args.client,str(audio)],check=True,timeout=40)
finally:server.shutdown();server.server_close();thread.join()
