"""Independent source-group aggregation check; no ML dependency or model queries."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    reports=ROOT/'training/reports';protocol=json.loads((reports/'repeat-coverage-v337-protocol.json').read_text());source=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz'
    assert sha(source)==protocol['dataset_sha256'] and sha(ROOT/'scripts/profile-repeat-coverage-v337.py')==protocol['implementation_sha256']
    report=json.loads((reports/'repeat-coverage-v337-profile.json').read_text());assert sha(reports/'repeat-coverage-v337-protocol.json')==report['protocol_sha256']
    rows=json.loads(gzip.decompress(source.read_bytes()));groups=collections.defaultdict(collections.Counter);seen=set();adjacent=collections.Counter()
    for r in rows:
        m=r['metadata']
        if m['requested_length']!=16:continue
        key=(m['split'],m['domain'],m['source_row']);assert key not in seen;seen.add(key)
        if r['target']['pitch']==r['input']['notes'][-1]['pitch']:adjacent[m['split']+'/'+m['domain']]+=1
        groups[m['split'],m['domain'],'all'][m['work_group']]+=1
        if m['source_fullhistory_kind'] in ('repeat_continue','repeat_exit'):groups[m['split'],m['domain'],m['source_fullhistory_kind']][m['work_group']]+=1
    assert len(seen)==11082
    for result in report['results']:
        counter=groups[result['split'],result['domain'],result['kind']];n=sum(counter.values())
        assert result['n']==n and result['source_groups']==len(counter) and result['group_counts']==dict(counter)
        assert result['largest_group_fraction']==(max(counter.values())/n if n else None)
    out=dict(complete=True,adjacent_same_targets=dict(adjacent),cohort_definition='repeat_continue/exit concern a source run of at least3same pitches; background can also contain adjacent same-pitch targets. Instrumental DEV has28adjacent-same targets but0continuations after the >=3same-pitch context.',independent_source_positions_checked=len(seen),profiles_verified=len(report['results']),profile_sha256=sha(reports/'repeat-coverage-v337-profile.json'),optimizer_updates=0,model_queries=0,installed=False)
    (reports/'repeat-coverage-v337-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
