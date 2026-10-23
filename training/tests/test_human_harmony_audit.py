import importlib.util
from pathlib import Path
import tempfile
import unittest
from music21 import stream, meter, note

spec = importlib.util.spec_from_file_location('harmony_audit', Path(__file__).resolve().parents[2] / 'scripts/audit-human-harmony.py')
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)

class HumanHarmonyAuditTests(unittest.TestCase):
    def run_audit(self, time_signature='4/4', analysis='Time Signature: 4/4\nm1 C: I\n'):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            score=stream.Score();part=stream.Part()
            for number in (1,2):
                bar=stream.Measure(number=number)
                if number==1:bar.append(meter.TimeSignature(time_signature))
                bar.append(note.Note('C4',quarterLength=meter.TimeSignature(time_signature).barDuration.quarterLength))
                part.append(bar)
            score.append(part);score.write('musicxml',fp=str(root/'score.xml'))
            (root/'analysis.txt').write_text(analysis)
            return audit_module.audit(root/'score.xml',root/'analysis.txt')

    def test_unlabelled_tail_not_invented(self):
        report=self.run_audit()
        self.assertEqual(report['alignment_errors'],[])
        self.assertEqual(report['score_measures_without_explicit_events'],[2])
        self.assertEqual(report['harmonic_events'],1)

    def test_different_meters_quarantined_even_when_first_onset_matches(self):
        report=self.run_audit('3/4')
        self.assertTrue(any('meter mismatch' in e for e in report['alignment_errors']))

    def test_missing_measure_quarantined(self):
        report=self.run_audit(analysis='Time Signature: 4/4\nm1 C: I\nm3 V\n')
        self.assertTrue(any('missing score measure' in e for e in report['alignment_errors']))
