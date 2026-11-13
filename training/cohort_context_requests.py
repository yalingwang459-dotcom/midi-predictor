"""Balance source cohorts by swapping existing requests, not changing their mix."""
SHORT_LENGTHS=(1,2,4,8,16,32)
def balanced_cohort_requests(base):
 if len(base)!=128:raise ValueError('Expected the frozen128source slots')
 if base[64:80]!=[64]*16 or any(type(q) is not int or q not in SHORT_LENGTHS for q in base[80:96]):raise ValueError('Expected legacy complete16/full + added16/short layout')
 out=list(base);out[72:80]=base[80:88];out[80:88]=base[72:80]
 assert sorted(out)==sorted(base)
 return out
