"""Export music21's semantic events without its expensive spanner tie-rewrite.

music21 reads notation and realizes dynamics. Default training follows notated
order, recording boundaries that windows cannot cross. Optional test expansion
uses a note-free navigation skeleton. This writer merges ties by voice/pitch and
emits PPQ MIDI; it does not invent pitches or harmonies.
"""
import mido


def measure_plan(part):
    """Expand a note-free navigation skeleton, avoiding copying graphical spanners."""
    from music21 import stream, note, repeat, spanner, bar
    measures = list(part.getElementsByClass(stream.Measure))
    if not measures:
        raise ValueError("源谱没有小节信息")
    skeleton = stream.Part()
    mapped = {}
    for i, original in enumerate(measures):
        measure = stream.Measure(number=i + 1)
        measure.append(note.Rest(quarterLength=original.duration.quarterLength))
        for side in ("leftBarline", "rightBarline"):
            boundary = getattr(original, side)
            if isinstance(boundary, bar.Repeat):
                setattr(measure, side, bar.Repeat(direction=boundary.direction, times=boundary.times))
        for mark in original.recurse().getElementsByClass(repeat.RepeatExpression):
            fresh = type(mark)()
            if hasattr(mark, "repeatAfterJump"):
                fresh.repeatAfterJump = mark.repeatAfterJump
            measure.insert(mark.getOffsetInHierarchy(original), fresh)
        skeleton.append(measure)
        mapped[id(original)] = measure
    for bracket in part.spannerBundle.getByClass(spanner.RepeatBracket):
        spans = [mapped[id(m)] for m in bracket.getSpannedElements() if id(m) in mapped]
        if not spans:
            raise ValueError("反复房子缺少小节范围")
        skeleton.insert(0, spanner.RepeatBracket(spans, number=bracket.number))
    plan = repeat.Expander(skeleton).measureMap()
    if not plan or len(plan) > 10 * len(measures):
        raise ValueError("反复展开超过上限或为空")
    return measures, plan


def score_to_midi(parsed, path, *, expand_repeats=False):
    from music21 import meter, tempo, volume, stream, dynamics, bar, repeat, spanner
    if len(parsed.parts) != 4:
        raise ValueError("源谱必须包含四个独立声部")
    programs = [p.getInstrument(returnDefault=False).midiProgram for p in parsed.parts]
    if programs != [40, 40, 41, 42]:
        raise ValueError(f"源谱乐器顺序不是弦乐四重奏：{programs}")
    first_measures = list(parsed.parts[0].getElementsByClass(stream.Measure))
    navigation = measure_plan(parsed.parts[0])[1] if expand_repeats else list(range(len(first_measures)))
    plans = []
    for part in parsed.parts:
        measures = list(part.getElementsByClass(stream.Measure))
        if len(measures) != len(first_measures) or any(a.number != b.number for a,b in zip(measures, first_measures)):
            raise ValueError("各声部小节编号/数量不一致，不能套用总谱反复路线")
        plans.append((measures, navigation))
    paddings = [float(measures[0].paddingLeft) for measures, _ in plans]
    if max(paddings) - min(paddings) > 1e-6:
        raise ValueError("各声部弱起长度不一致")
    padding = paddings[0]
    ppq = 960
    midi = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta, observed = [], {}
    unsafe_boundaries = set()
    def add_meta(tick, kind, value):
        key = (tick, kind)
        if key in observed and observed[key] != value:
            raise ValueError("声部之间的拍号/速度标注冲突")
        if key not in observed:
            msg = mido.MetaMessage(kind, numerator=value[0], denominator=value[1]) if kind == "time_signature" else mido.MetaMessage(kind, tempo=mido.bpm2tempo(value))
            meta.append((tick, 0, msg))
            observed[key] = value
    def track_from(events):
        track, last = mido.MidiTrack(), 0
        for tick, _, msg in sorted(events, key=lambda x: (x[0], x[1])):
            if tick < 0:
                raise ValueError("负数时间，停止转换")
            track.append(msg.copy(time=tick-last))
            last = tick
        return track
    grace_skipped = 0
    for channel, (part, (measures, plan)) in enumerate(zip(parsed.parts, plans)):
        durations = [float(m.duration.quarterLength) for m in measures]
        # realizeVolume extends Dynamic durations in place; restore them so a
        # first-measure dynamic cannot incorrectly lengthen the measure.
        dynamic_durations = [(m, m.duration.quarterLength) for m in part.recurse().getElementsByClass(dynamics.Dynamic)]
        volume.realizeVolume(part)
        for mark, duration in dynamic_durations:
            mark.duration.quarterLength = duration
        merged, pending = [], {}
        cursor = padding
        previous_index = None
        active_tempos, active_meters = [], []
        current_tempo, current_meter = None, (4, 4)
        for measure in measures:
            marks = list(measure.recurse().getElementsByClass((meter.TimeSignature, tempo.MetronomeMark)))
            marks.sort(key=lambda m: m.getOffsetInHierarchy(measure))
            for mark in marks:
                if mark.getOffsetInHierarchy(measure) != 0:
                    continue
                if isinstance(mark, meter.TimeSignature):
                    current_meter = (mark.numerator, mark.denominator)
                elif mark.getQuarterBPM() is not None:
                    current_tempo = round(mark.getQuarterBPM(), 6)
            active_tempos.append(current_tempo)
            active_meters.append(current_meter)
            for mark in marks:
                if isinstance(mark, meter.TimeSignature):
                    current_meter = (mark.numerator, mark.denominator)
                elif mark.getQuarterBPM() is not None:
                    current_tempo = round(mark.getQuarterBPM(), 6)
        for index in plan:
            measure = measures[index]
            if previous_index is None or index != previous_index + 1:
                tick = 0 if previous_index is None else round(cursor * ppq)
                add_meta(tick, "time_signature", active_meters[index])
                if active_tempos[index] is not None:
                    add_meta(tick, "set_tempo", active_tempos[index])
            for mark in measure.recurse().getElementsByClass((meter.TimeSignature, tempo.MetronomeMark)):
                tick = round((cursor + float(mark.getOffsetInHierarchy(measure))) * ppq)
                if previous_index is None and mark.getOffsetInHierarchy(measure) == 0:
                    tick = 0
                if isinstance(mark, meter.TimeSignature):
                    add_meta(tick, "time_signature", (mark.numerator, mark.denominator))
                elif mark.getQuarterBPM() is not None:
                    add_meta(tick, "set_tempo", round(mark.getQuarterBPM(), 6))
            voice_ids = {id(n): str(voice.id) for voice in measure.recurse().getElementsByClass(stream.Voice)
                         for n in voice.recurse().notes}
            if not expand_repeats and channel == 0:
                if isinstance(measure.leftBarline, bar.Repeat):
                    unsafe_boundaries.add(cursor)
                if isinstance(measure.rightBarline, bar.Repeat) or (measure.rightBarline and measure.rightBarline.type in ("final", "double")):
                    unsafe_boundaries.add(cursor + durations[index])
                if list(measure.recurse().getElementsByClass(repeat.RepeatExpression)):
                    unsafe_boundaries.add(cursor)
                    unsafe_boundaries.add(cursor + durations[index])
                for bracket in part.spannerBundle.getByClass(spanner.RepeatBracket):
                    if measure in bracket.getSpannedElements():
                        unsafe_boundaries.add(cursor)
                        unsafe_boundaries.add(cursor + durations[index])
            source = sorted(measure.recurse().notes, key=lambda n: (n.getOffsetInHierarchy(measure), n.priority))
            for obj in source:
                start = round((float(obj.getOffsetInHierarchy(measure)) + cursor) * ppq)
                duration = round(float(obj.quarterLength) * ppq)
                if duration <= 0:
                    grace_skipped += 1
                    continue
                voice_id = voice_ids.get(id(obj), "1")
                notes = obj.notes if obj.isChord else (obj,)
                velocity = max(1, min(127, round(127 * obj.volume.cachedRealized)))
                for note in notes:
                    pitch = note.pitch.ps
                    if abs(pitch - round(pitch)) > 1e-6:
                        raise ValueError("首阶段不支持微分音")
                    pitch = round(pitch)
                    tie = note.tie.type if note.tie else None
                    key = (voice_id, pitch)
                    if tie in ("continue", "stop"):
                        if key not in pending:
                            candidates = [k for k,v in pending.items() if k[1] == pitch and v["end"] == start]
                            if len(candidates) == 1:
                                key = candidates[0]
                        if key not in pending or pending[key]["end"] != start:
                            raise ValueError(f"连音线不连续：part={channel}, pitch={pitch}, tick={start}")
                        pending[key]["end"] = start + duration
                        if tie == "stop":
                            del pending[key]
                    else:
                        if key in pending:
                            raise ValueError("同音同声部连音线未结束")
                        row = {"p": pitch, "start": start, "end": start + duration, "v": velocity}
                        merged.append(row)
                        if tie == "start":
                            pending[key] = row
            cursor += durations[index]
            previous_index = index
        if pending:
            raise ValueError("源谱存在未结束连音线")
        events = [(0, -2, mido.MetaMessage("track_name", name=part.partName or f"part-{channel}")),
                  (0, -1, mido.Message("program_change", channel=channel, program=programs[channel]))]
        for row in merged:
            events.append((row["start"], 1, mido.Message("note_on", channel=channel, note=row["p"], velocity=row["v"])))
            events.append((row["end"], 0, mido.Message("note_off", channel=channel, note=row["p"], velocity=0)))
        midi.tracks.append(track_from(events))
    midi.tracks.insert(0, track_from(meta))
    midi.save(path)
    return {"grace_notes_skipped": grace_skipped, "pickup_padding_beats": padding,
            "midi_ppq": ppq, "measure_count": len(plans[0][1]),
            "repeat_mode": "expanded" if expand_repeats else "notated order; training windows cannot cross navigation boundaries",
            "window_boundaries_beats": sorted(unsafe_boundaries),
            "default_tempo_if_unmarked": not any(k[1] == "set_tempo" for k in observed)}
