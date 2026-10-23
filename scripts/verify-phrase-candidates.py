#!/usr/bin/env python3
"""Verify explicit phrase-start candidates; never infer phrase ends/cadence types."""
import argparse,hashlib,importlib.util,json,re,subprocess,warnings
from pathlib import Path
from music21 import converter,stream
spec=importlib.util.spec_from_file_location('harmony_audit',Path(__file__).with_name('audit-human-harmony.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
REVISION='1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35'
WORKS=('Schubert,_Franz/Schwanengesang,_D.957/13_Der_Doppelgänger',
       'Coleridge-Taylor,_Samuel/_/Oh,_the_Summer')


def explicit_starts(text):
    pending=None;starts=[]
    for line_number,line in enumerate(text.splitlines(),1):
        if line.startswith('Form:'):
            pending=(line_number,line) if re.search(r'\bphrase\b',line,re.I) else None
        elif pending:
            if re.match(r'^m\d+var',line):
                raise ValueError('Phrase heading anchored to an alternative reading; manual review required')
            match=re.match(r'^m(\d+)(?:-\d+)?\s',line)
            if match:
                starts.append(dict(heading_line=pending[0],heading=pending[1],measure=int(match.group(1))))
                pending=None
    return starts


def verify(root):
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    if revision!=REVISION:raise ValueError('Unreviewed revision')
    results=[]
    for work in WORKS:
        folder=root/'Corpus/OpenScore-LiederCorpus'/work
        score_path=folder/'score.mxl';analysis_path=folder/'analysis.txt'
        raw=analysis_path.read_text();analyst=next(l for l in raw.splitlines() if l.startswith('Analyst:'))
        if not analyst.startswith('Analyst: Mark Gotham'):raise ValueError('Unexpected attribution')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');score=converter.parse(str(score_path));alignment=helper.audit(score_path,analysis_path)
        if alignment['alignment_errors']:raise ValueError('Source/analysis alignment failed')
        rights=[str(v) for k,v in score.metadata.all() if k=='copyright']
        if 'OpenScore (CC0)' not in rights:raise ValueError('Missing source score CC0 attribution')
        measures={m.number:m for m in score.parts[0].getElementsByClass(stream.Measure)}
        starts=explicit_starts(raw)
        for item in starts:
            if item['measure'] not in measures:raise ValueError('Missing phrase-start measure')
            item['quarter_offset']=float(measures[item['measure']].offset)
            item['meaning']='Explicit phrase heading anchored to next source measure start, not a phrase end'
        parts=[str(p.partName) for p in score.parts]
        vocal=[p for p in parts if re.search(r'voice|singstimme|gesang|soprano|contralto|tenor|baritone|bass',p,re.I)]
        results.append(dict(work=work,score_sha256=alignment['score_sha256'],analysis_sha256=alignment['analysis_sha256'],
                            analyst=analyst,score_rights=rights,parts=parts,explicit_phrase_starts=starts,
                            harmony_alignment_errors=alignment['alignment_errors'],
                            melody_role='single named vocal part' if len(vocal)==1 else 'multiple vocal parts; no automatic melody choice',
                            approved_for_model_training=False,phrase_ends_known=False,cadence_types_known=False))
    return dict(repository='https://github.com/MarkGotham/When-in-Rome',revision=revision,works=results,
                explicit_start_count=sum(len(r['explicit_phrase_starts']) for r in results),
                analysis_license='CC-BY-SA-4.0 original Mark Gotham analyses; preserve source attribution',
                score_license='CC0 per MusicXML copyright metadata: OpenScore (CC0)',
                source_gap_resolved='Score attribution present in MusicXML even though analysis headers lacked it',
                limitations=['Only2works/9explicit phrase-start headings, not a complete training corpus',
                             'Musicological correctness and every unlabelled boundary not independently adjudicated',
                             'Phrase headings do not give typed cadence, phrase end or non-boundary negatives',
                             'One work has two vocal parts; do not silently choose a melody',
                             'Future phrase start may only be an output label, not a live oracle input'],
                trained=False,installed_in_desktop=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('repository',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();r=verify(a.repository);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'works':len(r['works']),'explicit_starts':r['explicit_start_count']}))
