"""Human labels for a small diagnostic set; unknown never means rejected."""

def preference_pairs(payload,expected_cases,*,schema='midi-listening-v40',letters='ABC'):
    if not isinstance(payload,dict) or payload.get('schema')!=schema:raise ValueError('Wrong review schema')
    cases=payload.get('cases')
    if not isinstance(cases,list):raise ValueError('Missing cases')
    mapped={}
    for case in cases:
        if not isinstance(case,dict) or not isinstance(case.get('id'),str) or case.get('id') in mapped:raise ValueError('Invalid or duplicate case')
        mapped[case.get('id')]=case
    if set(mapped)!=set(expected_cases):raise ValueError('Review case mismatch')
    pairs=[];summary=[]
    for ident in expected_cases:
        ratings=mapped[ident].get('ratings')
        if not isinstance(ratings,dict) or set(ratings)!=set(letters) or any(v not in ('natural','unnatural','unsure') for v in ratings.values()):raise ValueError('Invalid candidate labels')
        positive=[a for a in letters if ratings[a]=='natural'];negative=[a for a in letters if ratings[a]=='unnatural'];unknown=[a for a in letters if ratings[a]=='unsure']
        pairs.extend(dict(case=ident,preferred=a,rejected=b) for a in positive for b in negative)
        summary.append(dict(case=ident,natural=positive,unnatural=negative,unsure=unknown))
    return dict(cases=summary,pairs=pairs,scope='Human acceptability contrast only. All-natural/all-unnatural/unknown cases create no forced preference pairs. Cases share context, so pairs are not independent examples. The parser does not assign fit/gate roles; callers must enforce the frozen study cohorts.')


def store_feedback_cohorts(directory,cohorts,eligible):
    """Allow incomplete review refinement; freeze both cohorts before any fit."""
    import json
    from pathlib import Path
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    marker=root/'labels-locked.json'
    if marker.exists() and json.loads(marker.read_text())!=cohorts:
        raise ValueError('Study labels are frozen; use a new study version for revised labels')
    for phase,payload in cohorts.items():
        name='fit-labels.json' if phase=='fit' else 'locked-gate-labels.json'
        (root/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    if eligible and not marker.exists():
        marker.write_text(json.dumps(cohorts,ensure_ascii=False,indent=2)+'\n')
    return marker.exists()
