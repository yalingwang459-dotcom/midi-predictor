"""Synthetic fixtures test pipeline mechanics, never musical quality."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import mido
import torch

from training.midi_data import read_midi, select_quartet
from training.model import MusicTransformer, ModelConfig
from training.openscore import COMMIT, prepare, work_splits
from training.tokenizer import TOKENS, tid, decode_event, encode_events, example
from training.train import collate, load_data, train
from training.score_midi import score_to_midi, measure_plan
from training.prepare import windows
from training.predict import load_checkpoint, predict


def quartet_file(path, variant=0):
    midi = mido.MidiFile(ticks_per_beat=480)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    meta.append(mido.MetaMessage("set_tempo", tempo=600000))
    midi.tracks.append(meta)
    for i, (program, pitch) in enumerate(((40, 72), (40, 67), (41, 60), (42, 48))):
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=f"part-{i}"))
        track.append(mido.Message("program_change", program=program, channel=i))
        for n in range(16):
            p = pitch + (variant + n * (i + 1)) % 12
            track.append(mido.Message("note_on", note=p, channel=i, velocity=70 + i, time=0 if n == 0 else 120))
            track.append(mido.Message("note_off", note=p, channel=i, time=360))
        track.append(mido.MetaMessage("end_of_track", time=120))
        midi.tracks.append(track)
    midi.save(path)


def converted_fixture(root):
    scores = []
    for i in range(10):
        path = root / f"score{i}.mid"
        quartet_file(path, i)
        scores.append({"id": str(i), "work_id": f"fixture-work-{i}", "midi": path.name,
                       "midi_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (root / "converted.json").write_text(json.dumps({"commit": COMMIT, "license": "CC0-1.0",
                                                    "complete": True, "scores": scores}))


class MusicTrainingTests(unittest.TestCase):
    def test_notation_repeat_ties_and_tempo_match_reference_export(self):
        from music21 import stream, note, meter, tempo, instrument, bar, tie, dynamics
        score = stream.Score()
        for cls, pitch in ((instrument.Violin, 72), (instrument.Violin, 67), (instrument.Viola, 60), (instrument.Violoncello, 48)):
            part = stream.Part()
            part.insert(0, cls())
            m1, m2 = stream.Measure(number=1), stream.Measure(number=2)
            m1.append(meter.TimeSignature("4/4"))
            m1.insert(0, tempo.MetronomeMark(number=90))
            m1.insert(0, dynamics.Dynamic("p"))
            m1.leftBarline = bar.Repeat(direction="start")
            m2.rightBarline = bar.Repeat(direction="end", times=2)
            a = note.Note(pitch, quarterLength=3)
            b, c = note.Note(pitch+1, quarterLength=1), note.Note(pitch+1, quarterLength=1)
            b.tie, c.tie = tie.Tie("start"), tie.Tie("stop")
            m1.append(a); m1.append(b)
            m2.append(c); m2.append(note.Note(pitch+2, quarterLength=3))
            part.append(m1); part.append(m2)
            score.insert(0, part)
        self.assertEqual(measure_plan(score.parts[0])[1], [0, 1, 0, 1])
        with tempfile.TemporaryDirectory() as tmp:
            path, reference = Path(tmp) / "actual.mid", Path(tmp) / "reference.mid"
            score_to_midi(score, path, expand_repeats=True)
            score.write("midi", fp=str(reference))
            actual, expected = read_midi(path), read_midi(reference)
            notated_path = Path(tmp) / "notated.mid"
            conversion = score_to_midi(score, notated_path)
            notated = read_midi(notated_path)
        for a, b in zip(actual["tracks"], expected["tracks"]):
            self.assertEqual(a["program"], b["program"])
            self.assertEqual(a["notes"], b["notes"])
        self.assertEqual([n["duration_beats"] for n in actual["tracks"][0]["notes"]], [3, 2, 3, 3, 2, 3])
        self.assertAlmostEqual(actual["tempos"][0][1], 90, places=3)
        self.assertEqual(len(notated["tracks"][0]["notes"]), 3)
        self.assertIn(8, conversion["window_boundaries_beats"])

    def test_tie_across_implicit_and_explicit_first_voice(self):
        from music21 import stream, note, meter, instrument, tie
        score = stream.Score()
        for cls, pitch in ((instrument.Violin,72),(instrument.Violin,67),(instrument.Viola,60),(instrument.Violoncello,48)):
            part = stream.Part(); part.insert(0, cls())
            m1, m2 = stream.Measure(number=1), stream.Measure(number=2)
            m1.append(meter.TimeSignature("4/4"))
            a, b = note.Note(pitch, quarterLength=4), note.Note(pitch, quarterLength=4)
            a.tie, b.tie = tie.Tie("start"), tie.Tie("stop")
            m1.append(a)
            voice = stream.Voice(id=1); voice.append(b); m2.append(voice)
            part.append(m1); part.append(m2); score.insert(0,part)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tie.mid"
            score_to_midi(score,path)
            data = read_midi(path)
        self.assertTrue(all(len(t["notes"]) == 1 and t["notes"][0]["duration_beats"] == 8 for t in data["tracks"]))

    def test_windows_never_cross_meter_change(self):
        tracks = [{"program": p, "role": r, "notes": [
            {"pitch": 60+i, "start_beat": i*.5, "duration_beats": .5, "velocity": 80}
            for i in range(28)]} for p, r in ((40,"melody"),(40,"counter"),(41,"accompaniment"),(42,"bass"))]
        song = {"tracks": tracks, "meter": (4,4), "meters": [(0.,(4,4)),(8.,(3,4))], "tempos": [(0.,100)]}
        records = list(windows(song, "fixture", 1))
        self.assertEqual([r["start_beat"] for r in records], [0,4,8,11])
        self.assertEqual([r["length_ticks"] for r in records], [96,96,72,72])

    def test_midi_keeps_four_distinct_instruments_and_source_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.mid"
            quartet_file(path)
            song = read_midi(path)
        self.assertEqual([t["program"] for t in song["tracks"]], [40, 40, 41, 42])
        band = select_quartet(song["tracks"])
        self.assertEqual([t["role"] for t in band], ["melody", "accompaniment", "bass", "counter"])
        self.assertEqual([t["name"] for t in band], ["part-0", "part-2", "part-3", "part-1"])
        self.assertTrue(all(not t["is_drum"] for t in band))
        self.assertAlmostEqual(song["tempos"][0][1], 100)
        band[0]["program"] = 0
        with self.assertRaises(ValueError):
            select_quartet(band)

    def test_dangling_note_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.mid"
            mid = mido.MidiFile()
            mid.tracks.append(mido.MidiTrack([mido.Message("note_on", note=60)]))
            mid.save(path)
            with self.assertRaisesRegex(ValueError, "未结束"):
                read_midi(path)

    def test_event_roundtrip_preserves_triplet_grid_and_polyphony(self):
        notes = [(8, 0, 64, 16, 90), (8, 0, 67, 16, 90), (24, 2, 48, 48, 60)]
        encoded = encode_events(notes)
        decoded = [decode_event(encoded[i:i+5]) for i in range(0, len(encoded), 5)]
        self.assertEqual([n[:4] for n in decoded], [n[:4] for n in notes])

    def test_arrangement_targets_exclude_original_melody(self):
        record = {"song_id": "fixture", "length_ticks": 96, "meter": [4, 4], "tempo": 100,
                  "tracks": [{"program": 40, "role": "melody", "notes": [{"t": 0, "p": 72, "d": 24, "v": 80}]},
                             {"program": 42, "role": "bass", "notes": [{"t": 0, "p": 48, "d": 48, "v": 60}]}]}
        row = example(record)
        events = row["tokens"][row["target_start"]:-1]
        self.assertEqual(decode_event(events)[1], 1)
        x, y = collate([row])
        self.assertTrue((y[0, :row["target_start"]-1] == -100).all())
        self.assertEqual(y[0, row["target_start"]-1], row["tokens"][row["target_start"]])

    def test_split_is_by_whole_work_and_input_order_independent(self):
        names = [f"work-{i}" for i in range(20)]
        a, b = work_splits(names + names[:3]), work_splits(list(reversed(names)))
        self.assertEqual(a, b)
        self.assertEqual(set(a.values()), {"train", "validation", "test"})
        with self.assertRaises(ValueError):
            work_splits(names[:3])

    def test_preparation_checksum_leakage_and_real_gradient_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output, run = root / "sources", root / "prepared", root / "run"
            source.mkdir()
            converted_fixture(source)
            manifest = prepare(source, output)
            self.assertEqual(sum(manifest["song_counts"].values()), 10)
            # Hand-written fixtures can never become a usable music checkpoint.
            manifest["smoke_only"] = True
            (output / "manifest.json").write_text(json.dumps(manifest))
            _, data, _ = load_data(output)
            cfg = ModelConfig(dim=32, layers=1, heads=4, context=1536, dropout=0)
            torch.manual_seed(42)
            initial = MusicTransformer(cfg).embedding.weight.detach().clone()
            with contextlib.redirect_stdout(io.StringIO()):
                status = train(output, run, cfg=cfg, epochs=1, device="cpu", max_steps=2)
            checkpoint = torch.load(run / "best.pt", weights_only=True)
            self.assertFalse(torch.equal(initial, checkpoint["model"]["embedding.weight"]))
            self.assertEqual(status["step"], 2)
            self.assertEqual(checkpoint["epoch"], 0, "max_steps中断不能把整个epoch标成完成")
            self.assertTrue(status["trained"])
            self.assertFalse(status["ready_for_evaluation"])
            self.assertFalse(status["music_quality_verified"])
            with self.assertRaisesRegex(ValueError, "合成流程测试"):
                load_checkpoint(run / "best.pt", "cpu")
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = train(output, run, cfg=cfg, epochs=1, device="cpu", max_steps=3, resume=True)
            self.assertEqual(resumed["step"], 3)
            self.assertGreater(status["test"]["tokens"], 0)
            bad = output / "train.jsonl"
            original = bad.read_bytes()
            bad.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "校验和"):
                load_data(output)
            bad.write_bytes(original)
            data["test"][0]["song_id"] = data["train"][0]["song_id"]
            path = output / "test.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in data["test"]))
            manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            (output / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "泄漏"):
                load_data(output)

    def test_attention_has_no_future_leak_and_cache_matches_full_sequence(self):
        torch.manual_seed(7)
        cfg = ModelConfig(dim=32, layers=2, heads=4, context=64, dropout=0)
        model = MusicTransformer(cfg).eval()
        tokens = torch.randint(0, len(TOKENS), (1, 20))
        with torch.no_grad():
            full, _ = model(tokens)
            changed = tokens.clone()
            changed[:, 10:] = tid("EOS")
            altered, _ = model(changed)
            self.assertTrue(torch.allclose(full[:, :10], altered[:, :10], atol=1e-6))
            _, cache = model(tokens[:, :10], use_cache=True)
            suffix, _ = model(tokens[:, 10:], past=cache, use_cache=True)
            self.assertTrue(torch.allclose(suffix, full[:, 10:], atol=1e-6))
            _, cache = model(tokens[:, :19], use_cache=True)
            last, _ = model(tokens[:, 19:], past=cache, use_cache=True)
            self.assertTrue(torch.allclose(last, full[:, 19:], atol=1e-6))
        with self.assertRaisesRegex(ValueError, "上下文超长"):
            model(torch.zeros((1, 65), dtype=torch.long))

    def test_inference_grammar_uses_onset_ticks_and_keeps_condition(self):
        from types import SimpleNamespace
        record = {"song_id":"fixture","length_ticks":96,"tempo":100,"meter":[4,4],"tracks":[
            {"role":"melody","program":40,"notes":[{"t":0,"d":24,"p":72,"v":80}]},
            {"role":"bass","program":42,"notes":[{"t":0,"d":48,"p":48,"v":60}]}]}
        row = example(record)
        before = list(row["tokens"])
        forced = [tid(n) for n in ("POS_0","TRACK_1","PITCH_48","DUR_48","VEL_8","EOS")]
        class DeterministicTestModel:
            cfg = SimpleNamespace(context=1536)
            calls = 0
            def __call__(self, tokens, **kwargs):
                logits = torch.full((1,1,len(TOKENS)), -1000.)
                logits[0,0,forced[self.calls]] = 0
                self.calls += 1
                return logits, None
        header, notes = predict(DeterministicTestModel(),row,torch.device("cpu"))
        self.assertEqual(notes,[(0,1,48,48,68)])
        self.assertEqual(row["tokens"],before)
        self.assertEqual(header["tracks"][1]["program"],42)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
