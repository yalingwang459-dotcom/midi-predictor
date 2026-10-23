#!/usr/bin/env python3
"""Audit local RomanText/score alignment; never treat unlabelled bars as harmony truth."""
import argparse
import hashlib
import json
from pathlib import Path
from music21 import converter, roman, stream, meter


def audit(score_path, analysis_path):
    score = converter.parse(str(score_path))
    analysis = converter.parse(str(analysis_path), format='romanText')
    measures = {m.number: m for m in score.parts[0].getElementsByClass(stream.Measure)}
    events, errors = [], []
    if len(measures) != len(list(score.parts[0].getElementsByClass(stream.Measure))):
        errors.append("ambiguous duplicate score measure numbers")
    for rn in analysis.recurse().getElementsByClass(roman.RomanNumeral):
        measure = measures.get(rn.measureNumber)
        if measure is None:
            errors.append(f'missing score measure {rn.measureNumber}')
            continue
        am = rn.getContextByClass(stream.Measure)
        score_meter = measure.timeSignature or measure.getContextByClass(meter.TimeSignature)
        analysis_meter = am.timeSignature or am.getContextByClass(meter.TimeSignature)
        if score_meter is None or analysis_meter is None or score_meter.ratioString != analysis_meter.ratioString:
            errors.append(f"meter mismatch at measure {rn.measureNumber}")
        local = float(rn.getOffsetInHierarchy(am))
        if local < 0 or local >= float(measure.duration.quarterLength):
            errors.append(f'out-of-range event at measure {rn.measureNumber}')
            continue
        expected = float(measure.offset) + local
        actual = float(rn.getOffsetInHierarchy(analysis))
        if abs(actual - expected) > 1e-6:
            errors.append(f'offset mismatch at measure {rn.measureNumber}')
        events.append(dict(measure=rn.measureNumber, beat=float(rn.beat),
                           quarter_offset=expected, key=str(rn.key), figure=rn.figure))
    labelled = {e['measure'] for e in events}
    return dict(score_sha256=hashlib.sha256(Path(score_path).read_bytes()).hexdigest(),
                analysis_sha256=hashlib.sha256(Path(analysis_path).read_bytes()).hexdigest(),
                score_measures=len(measures), harmonic_events=len(events),
                measures_with_explicit_events=len(labelled),
                score_measures_without_explicit_events=sorted(set(measures)-labelled),
                alignment_errors=errors, events=events,
                scope='Timing alignment only; not independent verification of human harmonic judgments',
                missing_labels='Do not extrapolate final harmony into unannotated measures',
                inference_constraint='Whole-score human labels are supervision, not available input for live single-note inference',
                trained=False, installed_in_desktop=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('score', type=Path)
    p.add_argument('analysis', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    result = audit(args.score, args.analysis)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'events'}, ensure_ascii=False))
    if result['alignment_errors']:
        raise SystemExit(1)
