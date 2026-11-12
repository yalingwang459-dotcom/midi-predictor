"""Deterministic work-uniform source sampling; no target/category selection."""
import hashlib
from .fixed_size_batches import full_batches

def work_balanced_batches(rows,indices,seed,updates,batch_size):
    if not indices or len(set(indices))!=len(indices) or updates<1 or batch_size<1:raise ValueError('Invalid source batch request')
    by_work={}
    for i in indices:
        if not isinstance(i,int) or not 0<=i<len(rows):raise ValueError('Invalid source index')
        work=rows[i].get('canonical_work')
        if not isinstance(work,str) or not work:raise ValueError('Missing canonical work')
        by_work.setdefault(work,[]).append(i)
    works=sorted(by_work)
    streams={work:iter(full_batches(by_work[work],int.from_bytes(hashlib.sha256(f'{seed}:{work}'.encode()).digest()[:8],'little'),updates*batch_size,1)) for work in works}
    for step,work_slots in full_batches(works,seed,updates,batch_size):
        yield step,[next(streams[work])[1][0] for work in work_slots]
