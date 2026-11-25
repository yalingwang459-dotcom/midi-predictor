"""Safe checkpoint inspection and strict pinned core loading; never call upstream loader."""
import os,sys,types,importlib,hashlib,json,tarfile
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];CACHE=Path('/workspace/pretrained-model-cache/notochord-v282');REV='a17ddd350e7fe45271b21f0e16672e3abfadb5f0'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe_checkpoint():
 report=json.loads((ROOT/'training/reports/notochord-v282-download.json').read_text());path=Path(report['local_cache']);assert path.stat().st_size==report['bytes'] and sha(path)==report['sha256'];unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(path);allowed_names={'numpy.dtype','numpy.core.multiarray._reconstruct','numpy.ndarray'};assert set(unsafe)<=allowed_names,unsafe
 allow=[np.ndarray,np.dtype,(np._core.multiarray._reconstruct,'numpy.core.multiarray._reconstruct'),type(np.dtype('uint32'))]
 with torch.serialization.safe_globals(allow):obj=torch.load(path,map_location='cpu',weights_only=True)
 return obj,unsafe

def core_module():
 report=json.loads((ROOT/'training/reports/notochord-v281-source-review.json').read_text());archive=ROOT/'training/research-archives/notochord-v281/upstream-source-evidence.tar.gz';assert sha(archive)==report['source_archive_sha256'];dest=CACHE/('source-'+REV)
 with tarfile.open(archive) as t:
  for row in report['source_manifest']:
   path=Path(row['path']);assert not path.is_absolute() and '..' not in path.parts;raw=t.extractfile(str(path)).read();assert hashlib.sha256(raw).hexdigest()==row['sha256'];target=dest/path;target.parent.mkdir(exist_ok=True,parents=True)
   if target.exists():assert target.read_bytes()==raw
   else:target.write_bytes(raw)
 os.environ['XDG_DATA_HOME']=str(CACHE/'runtime-data');package='notochord_pinned_v282';module=types.ModuleType(package);module.__path__=[str(dest/'src/notochord')];sys.modules[package]=module
 # Only reviewed core modules imported; package __init__/MIDI apps are bypassed.
 return importlib.import_module(package+'.model')

def main():
 torch.set_num_threads(1);rp=ROOT/'training/reports/notochord-v282-load.json';assert not rp.exists(),'Frozen load probe';obj,unsafe=safe_checkpoint();source=core_module();kw=obj['kw']['model'];model=source.Notochord(**kw);state=obj['model_state'];expected=model.state_dict();missing=sorted(set(expected)-set(state));unexpected=sorted(set(state)-set(expected));shapes=[dict(key=k,expected=list(expected[k].shape),checkpoint=list(state[k].shape)) for k in set(expected)&set(state) if expected[k].shape!=state[k].shape];report=dict(checkpoint_sha256=json.loads((ROOT/'training/reports/notochord-v282-download.json').read_text())['sha256'],weights_only=True,numpy_data_allowlist=unsafe,actual_model_config=kw,checkpoint_tensor_values=sum(v.numel() for v in state.values() if isinstance(v,torch.Tensor)),missing_keys=missing,unexpected_keys=unexpected,shape_mismatches=shapes,strict_load_passed=False,source_revision=REV,upstream_from_checkpoint_called=False,optimizer_updates=0,installed=False,music_quality_verified=False,latency_certified=False)
 if missing or unexpected or shapes:
  rp.write_text(json.dumps(report,indent=2)+'\n');print('INCOMPATIBLE',json.dumps(report,indent=2));return
 model.load_state_dict(state,strict=True);model.eval();model.reset();report.update(strict_load_passed=True,trainable_parameter_count=sum(p.numel() for p in model.parameters()),parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),reset_executed=True);rp.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
