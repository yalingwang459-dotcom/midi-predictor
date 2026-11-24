"""Source-only balanced pattern transitions; never generate or relabel pitches."""
from .contour_probability_audit import tail_direction
KINDS=('direction_exit','direction_continue','repeat_exit','repeat_continue')
def transition_kind(pitches,i):
 if i<3 or i+1>=len(pitches):return None
 q=pitches[i-3:i+1];target=pitches[i+1];sign,run=tail_direction(q)
 if run==3:return 'direction_continue' if (target-q[-1])*sign>0 else 'direction_exit'
 if len(set(q))==1:return 'repeat_continue' if target==q[-1] else 'repeat_exit'
 return None

def source_pools(lines):
 return [{kind:[i for i in range(len(line['targets'])) if transition_kind([n['pitch'] for n in line['notes']],i)==kind] for kind in KINDS} for line in lines]

def select_position(original,length,pools,slot,draw):
 kind=KINDS[slot%len(KINDS)]
 if length<4:return original,'short_context_kept'
 pool=pools[kind]
 return (pool[draw%len(pool)],kind) if pool else (original,'empty_pool_kept')
