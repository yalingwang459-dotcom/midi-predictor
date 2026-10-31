"""Detect exact transposed path cycles at fixed8-event resolution, any memory size."""
def block_cycle_summary(anchor,events):
 triples=[(b[2]-a[2],b[0]-a[0]-a[3],b[3]) for a,b in zip([anchor]+events,events)]
 blocks=[tuple(triples[i:i+8]) for i in range(0,len(triples)-7,8)]
 result=[]
 for period in range(1,5):
  span=best=0
  for i,value in enumerate(blocks):
   span=span+1 if i>=period and value==blocks[i-period] else min(i+1,period)
   best=max(best,span)
  result.append(dict(period_blocks=period,maximum_cycles=best//period,repeated_notes=(best//period)*period*8 if best//period>=2 else 0))
 return result
