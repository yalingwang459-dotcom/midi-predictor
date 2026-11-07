"""Deterministic complete shuffled passes followed by a fixed-budget partial pass."""
import random

def fixed_batches(indices,seed,updates,batch_size):
 if not indices or updates<1 or batch_size<1 or len(set(indices))!=len(indices):raise ValueError('Invalid source/update budget')
 rng=random.Random(seed);step=0;pass_index=0
 while step<updates:
  order=list(indices);rng.shuffle(order)
  for at in range(0,len(order),batch_size):
   yield pass_index,order[at:at+batch_size];step+=1
   if step>=updates:return
  pass_index+=1
