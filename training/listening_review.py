"""Human labels for a small diagnostic set; unknown never means rejected."""

def preference_pairs(payload,expected_cases):
    if payload.get('schema')!='midi-listening-v40':raise ValueError('Wrong review schema')
    cases=payload.get('cases')
    if not isinstance(cases,list):raise ValueError('Missing cases')
    mapped={}
    for case in cases:
        if not isinstance(case,dict) or case.get('id') in mapped:raise ValueError('Invalid or duplicate case')
        mapped[case.get('id')]=case
    if set(mapped)!=set(expected_cases):raise ValueError('Review case mismatch')
    pairs=[];summary=[]
    for ident in expected_cases:
        ratings=mapped[ident].get('ratings')
        if not isinstance(ratings,dict) or set(ratings)!=set('ABC') or any(v not in ('natural','unnatural','unsure') for v in ratings.values()):raise ValueError('Invalid candidate labels')
        positive=[a for a in 'ABC' if ratings[a]=='natural'];negative=[a for a in 'ABC' if ratings[a]=='unnatural'];unknown=[a for a in 'ABC' if ratings[a]=='unsure']
        pairs.extend(dict(case=ident,preferred=a,rejected=b) for a in positive for b in negative)
        summary.append(dict(case=ident,natural=positive,unnatural=negative,unsure=unknown))
    return dict(cases=summary,pairs=pairs,scope='Human acceptability contrast only. All-natural/all-unnatural/unknown cases create no forced preference pairs. Cases share context, so pairs are not independent examples. Labels are diagnostic holdout,not training data.')
