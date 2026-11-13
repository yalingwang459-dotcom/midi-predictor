"""TRAIN-only authentic length coverage; never a note-generation policy."""
DENSE_LENGTHS=tuple(n for n in range(1,64) if n not in (1,2,4,8,16,32))
DENSE_SLOTS=(0,8,32,40,64,72,96,112)
def dense_requests(base,extra):
 if len(base)!=128 or len(extra)!=8:raise ValueError('Invalid per-occurrence requests')
 if any(type(n) is not int or n not in DENSE_LENGTHS for n in extra):raise ValueError('Unsupported dense request')
 if any(base[i]!=64 for i in DENSE_SLOTS):raise ValueError('Only original full-context slots may change')
 out=list(base)
 for i,n in zip(DENSE_SLOTS,extra):out[i]=n
 return out
