"""Descriptive source-group coverage, without training or model queries."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    source=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz';rows=json.loads(gzip.decompress(source.read_bytes()));reports=ROOT/'training/reports'
    p=dict(date='2026-11-26',scope='Exploratory source-group coverage audit after v336 training, without model calls/updates or DEV selection. Groups are split identity units, not necessarily individual pieces. Concentration is descriptive, not proof of a root cause.',dataset_sha256=sha(source),implementation_sha256=sha(Path(__file__)),optimizer_updates=0,installed=False)
    pp=reports/'repeat-coverage-v337-protocol.json'
    if pp.exists():assert json.loads(pp.read_text())==p
    else:pp.write_text(json.dumps(p,indent=2)+'\n')
    result=[]
    for split in ('train','development'):
        for domain in ('old','new'):
            selected=[r for r in rows if r['metadata']['split']==split and r['metadata']['domain']==domain and r['metadata']['requested_length']==16]
            for kind in ('all','repeat_continue','repeat_exit'):
                rr=[r for r in selected if kind=='all' or r['metadata']['source_fullhistory_kind']==kind]
                counts=collections.Counter(r['metadata']['work_group'] for r in rr)
                result.append(dict(split=split,domain=domain,kind=kind,n=len(rr),source_groups=len(counts),largest_group_fraction=max(counts.values())/len(rr) if rr else None,
                    group_counts=dict(sorted(counts.items(),key=lambda item:(-item[1],item[0])))))
    out=dict(complete=True,protocol_sha256=sha(pp),optimizer_updates=0,model_queries=0,results=result,scope=p['scope'],installed=False)
    (reports/'repeat-coverage-v337-profile.json').write_text(json.dumps(out,indent=2)+'\n')
    for r in result:print({k:v for k,v in r.items() if k!='group_counts'})
if __name__=='__main__':main()
