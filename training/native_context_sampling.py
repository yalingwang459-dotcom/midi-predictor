"""Balance actual stored context lengths; never fabricate shorter histories/targets."""
BUCKETS=('1','2-4','5-16','17-64')
def bucket(n):return '1' if n==1 else '2-4' if n<=4 else '5-16' if n<=16 else '17-64'
def pools(index):
 result={s:{b:{} for b in BUCKETS} for s in index.pools}
 for i,(style,group,n,*_) in enumerate(index.meta):result[style][bucket(n)].setdefault(group,[]).append(i)
 if any(not groups for bins in result.values() for groups in bins.values()):raise ValueError('Missing actual source context bucket')
 return result

def sample(pool,style,n,rng):
 if n%4:raise ValueError('Need equal integral coverage for four context strata')
 result=[]
 for groups in pool[style].values():
  names=sorted(groups)
  result.extend(rng.choice(groups[rng.choice(names)]) for _ in range(n//4))
 return result
