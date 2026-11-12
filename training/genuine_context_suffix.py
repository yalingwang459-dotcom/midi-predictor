"""Authentic shorter observed source suffixes; target and known clock stay unchanged."""
from .adjacent_written_attack import adjacent_features
from .register_written_attack import batch

def suffix_view(row,view,requested):
    if not isinstance(requested,int) or not 1<=requested<=64:raise ValueError('Invalid observed suffix length')
    if not 1<=len(view)<=64 or len(view)!=len(row['observed']):raise ValueError('Misaligned observed source view')
    tokens=row['observed'][-requested:];original=view[-len(tokens):]
    # Recompute adjacent intervals: the first remaining attack cannot reveal a
    # preceding pitch that was removed. Keep its true known clock/register.
    return [a+list(v[3:9]) for a,v in zip(adjacent_features(tokens),original)]

def suffix_batch(rows,ids,views,requests,dv,wv):
    if len(ids)!=len(requests):raise ValueError('Missing per-occurrence context requests')
    local_rows=[];local_views=[]
    for i,length in zip(ids,requests):
        local_rows.append(dict(rows[i],observed=rows[i]['observed'][-length:]))
        local_views.append(suffix_view(rows[i],views[i],length))
    return batch(local_rows,list(range(len(ids))),local_views,dv,wv)

def half_short_requests(short64):
    if len(short64)!=64 or any(v not in (1,2,4,8,16,32) for v in short64):raise ValueError('Invalid short-context stream')
    # Source ID order stays old32,horn32,complete32,repeat16,Purcell16.
    return ([64]*16+short64[:16]+[64]*16+short64[16:32]+[64]*16+short64[32:48]+[64]*8+short64[48:56]+[64]*8+short64[56:64])
