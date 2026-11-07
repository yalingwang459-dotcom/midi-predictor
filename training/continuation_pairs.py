"""True contiguous source futures for training-only association, not musicality labels."""
import hashlib,json,math
from fractions import Fraction

def wait_quarters(row):return sum((Fraction(t['written_duration_quarters']) for t in row['target_intervening_timing']),Fraction(0))

def continuation_pairs(rows,horizon=8):
 links={}
 for row in rows:
  k=(row['canonical_work'],row['source_line'],row['source_previous_event_index'])
  if k in links:raise ValueError('Ambiguous source continuation link')
  links[k]=row
 result=[]
 for row in rows:
  anchor=row['observed'][-1]['pitch'];previous=anchor;current=row;vector=[];signature=[];indices=[]
  for step in range(horizon):
   event=current['target'];pitch=event['pitch'];duration=Fraction(event['written_duration_quarters']);wait=wait_quarters(current);grace=int(event['role']=='grace');delta=pitch-anchor;interval=pitch-previous
   vector.extend([delta/12,interval/12,math.log1p(float(duration)),math.log1p(float(wait)),float(grace)]);signature.append([delta,interval,str(duration),str(wait),grace]);indices.append(current['source_target_event_index']);previous=pitch
   if step==horizon-1:break
   key=(row['canonical_work'],row['source_line'],current['source_target_event_index']);following=links.get(key)
   if following is None:break
   if following['observed'][-1]!=current['target']:raise ValueError('Broken original-source attack link')
   current=following
  valid=len(indices)==horizon;key=hashlib.sha256(json.dumps(signature,separators=(',',':')).encode()).hexdigest() if valid else None
  result.append(dict(valid=valid,descriptor=vector if valid else None,key=key,source_future_event_indices=indices if valid else []))
 return result
