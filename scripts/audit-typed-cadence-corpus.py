#!/usr/bin/env python3
"""Read-only aggregate audit of NC-SA research candidate; no labels/weights exported."""
import argparse,csv,hashlib,json,math,subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
REVISION='5337257a5318711e6302cfe85c3f1a6ade3c6271'


def position_error(row,measure):
    try:
        onset=4*float(Fraction(row['mc_onset']));duration=float(Fraction(measure['duration_qb']))
        if onset<0 or onset>duration+1e-6:return 'outside measure'
        if any(str(v).lower() in ('','nan','none') for v in (measure['quarterbeats'],row['quarterbeats'])):return 'unknown timeline'
        expected=float(Fraction(measure['quarterbeats']))+onset;actual=float(Fraction(row['quarterbeats']))
        if not math.isfinite(actual) or not math.isfinite(expected):return 'unknown timeline'
        if abs(actual-expected)>1e-5:return 'absolute offset mismatch'
    except (ValueError,ZeroDivisionError,KeyError):return 'unparseable position'
    return None


def audit(root):
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:raise ValueError('Unreviewed revision')
    license_text=(root/'LICENSE').read_text()
    if not license_text.startswith('Attribution-NonCommercial-ShareAlike 4.0 International'):raise ValueError('Unexpected license')
    cadences=Counter();phrases=Counter();errors=Counter();works=[];total=0
    for path in sorted((root/'harmonies').glob('*.harmonies.tsv')):
        stem=path.name.removesuffix('.harmonies.tsv');mp=root/'measures'/(stem+'.measures.tsv')
        measures={r['mc']:r for r in csv.DictReader(mp.open(),delimiter='\t')}
        count=0;local=Counter()
        for row in csv.DictReader(path.open(),delimiter='\t'):
            total+=1
            if row['cadence']:cadences[row['cadence']]+=1
            if row['phraseend']:phrases[row['phraseend']]+=1
            if row['cadence'] or row['phraseend']:
                count+=1
                error='missing encoded measure' if row['mc'] not in measures else position_error(row,measures[row['mc']])
                if error:local[error]+=1;errors[error]+=1
        works.append(dict(movement=stem,composition_group=stem.split('-')[0],annotated_event_rows=count,
                          position_issues=dict(local),harmony_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          measures_sha256=hashlib.sha256(mp.read_bytes()).hexdigest()))
    return dict(repository='https://github.com/DCMLab/mozart_piano_sonatas',revision=revision,
                license='CC-BY-NC-SA-4.0',license_sha256=hashlib.sha256((root/'LICENSE').read_bytes()).hexdigest(),
                citation='Hentschel, Neuwirth & Rohrmeier (2021), The Annotated Mozart Sonatas: Score, harmony, and cadence; doi:10.5334/tismir.63',
                movements=len(works),composition_groups=len(set(w['composition_group'] for w in works)),
                total_harmony_rows=total,typed_cadence_counts=dict(cadences),raw_phrase_marker_counts=dict(phrases),
                position_issues=dict(errors),works=works,
                scope='Table-level timing consistency only; no independent musicological verification or score-note alignment',
                limitations=['NC-SA data is not approved for product/commercial training or redistribution here',
                             'Blank cadence/phrase fields are not automatically non-boundary negative labels',
                             'Repeat endings and multiple annotation layers need event identity review',
                             'Piano is polyphonic; top notes are not automatically a verified melody',
                             'Split by sonata/composition, not random notes or independent movements'],
                raw_labels_exported=False,trained=False,installed_in_desktop=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=audit(a.repository);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:r[k] for k in ('movements','composition_groups','typed_cadence_counts','raw_phrase_marker_counts','position_issues')}))
