"""Finite source-coverage schedule; no altered notes, targets or inference rules."""
import hashlib

def coverage_positions(lines):
 rows=[]
 for li,line in enumerate(lines):
  ps=[n['pitch'] for n in line['notes']]
  for i,t in enumerate(line['targets']):
   if i>=3 and len(set(ps[i-3:i+1]))==1:rows.append((li,i))
 return sorted(rows,key=lambda p:hashlib.sha256(f'coverage272|{p[0]}:{p[1]}'.encode()).hexdigest())
def replace_scheduled(newdraws,step,positions,full_context):
 if len(newdraws)!=12 or len(positions)!=29 or step<0:raise ValueError('Frozen 12-query/29-position schedule required')
 out=list(newdraws)
 for j in range(2):
  li,i=positions[(2*step+j)%len(positions)];out[10+j]=(1,li,i,16 if full_context else newdraws[10+j][3])
 return out
