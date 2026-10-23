"""Export only learned tensors (no optimizer/pickle) with pinned provenance."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import torch
from safetensors.torch import save_file
from training.interval_note_model import IntervalNoteModel
p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args()
checkpoint=Path(a.checkpoint);state=torch.load(checkpoint,map_location='cpu',weights_only=True)
if state.get('model_type')!='interval-note-gru' or state.get('step',0)<=0:raise ValueError('Not a trained interval-note checkpoint')
model=IntervalNoteModel();model.load_state_dict(state['model'],strict=True)
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(out))
info=dict(model='interval-note-gru-v2',architecture='2-layer GRU, hidden128, 16-note history, four categorical heads',
 parameters=sum(p.numel() for p in model.parameters()),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size,
 trained_steps=state['step'],epoch=state['epoch'],data_hash=state['data_hash'],
 training_source='OpenScore/StringQuartets',source_revision='9be3df2ace482130fe031b9e8a647cdf112ed243',source_license='CC0-1.0',
 checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
 scope='Classical independent staff excerpts; not pop/R&B trained or aesthetic-certified',music_quality_verified=False)
out.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2))
