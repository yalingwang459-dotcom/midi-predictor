"""Fixed corpus-level work weights, independent of note class or direction."""
from collections import Counter

def work_weights(work_ids):
 counts=Counter(work_ids)
 if not counts:raise ValueError('Empty training corpus')
 return {work:len(work_ids)/(len(counts)*count) for work,count in counts.items()}
