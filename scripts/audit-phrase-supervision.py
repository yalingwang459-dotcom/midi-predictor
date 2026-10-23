#!/usr/bin/env python3
"""Fail-closed semantic audit: a converted Phrase type is not independent supervision."""
import argparse,hashlib,json,re,subprocess
from collections import Counter
from pathlib import Path

BARE_BAR=re.compile(r'(?<![:|])\|\|(?![:|])')
KEY_AFTER=re.compile(r'\s*(?:b\d+(?:\.\d+)?\s+)?[A-Ga-g][#b-]*:')


def candidates(text):
    bars=[];forms=[];cadences=[]
    for number,line in enumerate(text.splitlines(),1):
        if re.match(r'^Form:',line,re.I) and re.search(r'\bphrase\b',line,re.I):
            forms.append(dict(line=number,text=line))
        if re.match(r'^Cadence:',line,re.I):
            cadences.append(dict(line=number,text=line,status='requires schema/location review'))
        if re.match(r'^m\d',line):
            for match in BARE_BAR.finditer(line):
                bars.append(dict(line=number,pivot_key_follows=bool(KEY_AFTER.match(line[match.end():])),
                                 status='unresolved; not training truth'))
    return dict(double_bar_candidates=bars,explicit_phrase_forms=forms,explicit_cadence_fields=cadences)


def audit(root,inventory):
    info=json.loads(inventory.read_text())
    actual=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if actual!=info['revision']:raise ValueError('Corpus revision mismatch')
    source=root/'Corpus/OpenScore-LiederCorpus';rows=[];counts=Counter()
    for entry in info['works']:
        path=source/entry['work']/'analysis.txt';raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=entry['analysis_sha256']:raise ValueError('Analysis changed')
        found=candidates(raw.decode());row=dict(work=entry['work'],alignment_status=entry['status'],**found)
        if entry['status']=='aligned':
            counts['aligned_scores']+=1
            counts['raw_double_bar_candidates']+=len(found['double_bar_candidates'])
            counts['key_follows_double_bar']+=sum(c['pivot_key_follows'] for c in found['double_bar_candidates'])
            counts['explicit_phrase_forms']+=len(found['explicit_phrase_forms'])
            counts['explicit_cadence_fields']+=len(found['explicit_cadence_fields'])
            dez=path.with_name('analysis_dez_format.dez')
            if dez.exists():
                row['converted_sha256']=hashlib.sha256(dez.read_bytes()).hexdigest()
                labels=json.loads(dez.read_text()).get('labels',[])
                row['converted_type_counts']=dict(Counter(l.get('type') for l in labels))
                counts['converted_phrase_segments']+=row['converted_type_counts'].get('Phrase',0)
        rows.append(row)
    files={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ('syntax.md','Code/converters_local.py')}
    return dict(repository=info['repository'],revision=actual,evidence_file_hashes=files,counts=dict(counts),
                evidence=['syntax.md: || is also used for pivot chords',
                          'Code/converters_local.py retrieve_phrase: derives Phrase from || tokens',
                          'deduce_durations/fill_empty_initial can expand or synthesize segments; not extra human judgements'],
                approved_phrase_targets=0,approved_cadence_type_targets=0,
                decision='Do not train phrase or cadence heads from converted labels until semantic review and time alignment',
                limitations=['No explicit cadence field does not prove analysts never describe a cadence in free text',
                             'A key after || is a pivot-use candidate, not proof no phrase boundary coincides',
                             'Explicit Form:Phrase is a candidate needing location review, not automatic interval supervision'],
                trained=False,installed_in_desktop=False,works=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('inventory',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();result=audit(a.repository,a.inventory)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result['counts']))
