"""Native transaction acceptance equals full replay, including cancel and edits."""
import contextlib,importlib.util,io,json,sys
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
s=importlib.util.spec_from_file_location('baseline',ROOT/'scripts/verify-notochord-incremental-v283.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
from training.notochord_transaction import NativeTransaction,snapshot,rng_state

def equal(a,b):
 if isinstance(a,torch.Tensor):return torch.equal(a,b)
 if isinstance(a,np.ndarray):return np.array_equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def main():
 torch.set_num_threads(1);obj,_=base.loader.safe_checkpoint();source=base.loader.core_module();models=[]
 for _ in range(2):
  m=source.Notochord(**obj['kw']['model']);m.load_state_dict(obj['model_state'],strict=True);m.eval();models.append(m)
 del obj
 a,b=models;cons=source.EventConstraints(note_on_map={1:set(range(128))},note_off_map={1:set(range(128))},max_polyphony=1);tx=NativeTransaction(b,cons)
 protocol=json.loads((ROOT/'training/reports/notochord-v282-benchmark-protocol.json').read_text());count=0;traces=[]
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  for cid in (10,12):
   for stream in (17,29):
    events=list(base.encode_event_prefix(protocol['cases'][cid]['prefix'],len(protocol['cases'][cid]['prefix'])-1,80)['events']);tx.rebuild(events)
    for i in range(24):
     base.seed(stream+cid*1000+i*100000);a.reset()
     for e in events:a.feed(**e)
     expected=base.pair(a,cons)
     base.seed(stream+cid*1000+i*100000);before=snapshot(b);rng=rng_state();preview=tx.preview()
     assert equal(before,snapshot(b)) and equal(rng,rng_state()) and preview==expected
     tx.cancel();assert equal(before,snapshot(b))
     try:tx.accept();raise AssertionError('cancel accepted')
     except RuntimeError:pass
     assert tx.preview()==expected;assert tx.accept()==expected
     assert equal(snapshot(a),snapshot(b));events.extend(expected);count+=1
     # Undo and redo through authoritative full event rebuild; pending suggestion invalidates.
     if i in (0,12,23):
      tx.preview();tx.rebuild(events[:-2])
      try:tx.accept();raise AssertionError('stale accepted')
      except RuntimeError:pass
      tx.rebuild(events);assert equal(snapshot(a),snapshot(b))
    traces.append(dict(case=cid,stream=stream,events=events))
 # Exception halfway through a preview must restore all runtime state and RNG.
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):tx.preview()
 before=snapshot(b);rng=rng_state();original=b.sample;calls=[0]
 def fail(*args,**kw):
  calls[0]+=1
  if calls[0]==2:raise ValueError('injected offset failure')
  return original(*args,**kw)
 b.sample=fail
 with torch.inference_mode(),contextlib.redirect_stdout(io.StringIO()):
  try:tx.preview();raise AssertionError('injected error absent')
  except ValueError:pass
 b.sample=original
 assert equal(before,snapshot(b)) and equal(rng,rng_state()) and tx.pending is None
 out=dict(complete=True,accepted_pairs_exact= count,preview_cancel_rng_and_full_state_preserved=True,undo_redo_rebuild_stale_rejection_checks=12,partial_preview_exception_restores_state=True,scope='CPU serialized research transactions, not GUI/backend integration. RNG preserved externally; caller must manage independent sampling stream. No quality improvement or training.',optimizer_updates=0,installed=False,traces=traces)
 (ROOT/'training/reports/notochord-v284-transactions.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='traces'},indent=2))
if __name__=='__main__':main()
