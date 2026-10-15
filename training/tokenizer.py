"""MIDI event vocabulary, not text/JSON tokens. Times use 24 ticks per quarter beat."""
import math

TPB = 24
MAX_TICKS = 768
ROLES = ("melody", "accompaniment", "bass", "drums", "counter")
TOKENS = ["PAD", "BOS", "EOS", "ARRANGE", "CONTINUE", "CONDITION", "TARGET", "END_META"]
TOKENS += [f"LEN_{i}" for i in range(1, MAX_TICKS + 1)]
TOKENS += [f"TEMPO_{i}" for i in range(20, 301, 5)]
TOKENS += [f"METER_{n}_{d}" for n in range(1, 17) for d in (2, 4, 8, 16)]
TOKENS += [f"TRACK_{i}" for i in range(5)] + [f"PROGRAM_{i}" for i in range(129)]
TOKENS += [f"ROLE_{r}" for r in ROLES]
TOKENS += [f"POS_{i}" for i in range(MAX_TICKS)]
TOKENS += [f"PITCH_{i}" for i in range(128)]
TOKENS += [f"DUR_{i}" for i in range(1, MAX_TICKS + 1)]
TOKENS += [f"VEL_{i}" for i in range(16)]
VOCAB = {name: i for i, name in enumerate(TOKENS)}

def tid(name):
    return VOCAB[name]

def prefix(record, task):
    length = record["length_ticks"]
    n, d = record["meter"]
    tempo = max(20, min(300, 5 * round(record["tempo"] / 5)))
    out = [tid("BOS"), tid(task), tid(f"LEN_{length}"), tid(f"TEMPO_{tempo}"), tid(f"METER_{n}_{d}")]
    for i, track in enumerate(record["tracks"]):
        out += [tid(f"TRACK_{i}"), tid(f"PROGRAM_{128 if track['role'] == 'drums' else track['program']}"), tid("ROLE_" + track["role"])]
    return out + [tid("END_META"), tid("CONDITION")]

def encode_events(events):
    out = []
    for pos, track, pitch, duration, velocity in sorted(events, key=lambda n: (n[0], n[1], n[2])):
        out += [tid(f"POS_{pos}"), tid(f"TRACK_{track}"), tid(f"PITCH_{pitch}"), tid(f"DUR_{duration}"), tid(f"VEL_{min(15, max(0, (velocity - 1) // 8))}")]
    return out

def events(record):
    return [(n["t"], i, n["p"], n["d"], n["v"]) for i, tr in enumerate(record["tracks"]) for n in tr["notes"]]

def example(record, task="ARRANGE", drop_context=False):
    all_events = events(record)
    if task == "ARRANGE":
        condition = [e for e in all_events if record["tracks"][e[1]]["role"] == "melody"]
        target = [e for e in all_events if record["tracks"][e[1]]["role"] != "melody"]
    else:
        cut = record["length_ticks"] // 2
        condition = [e for e in all_events if e[0] < cut and (not drop_context or record["tracks"][e[1]]["role"] == "melody")]
        target = [e for e in all_events if e[0] >= cut]
    if not condition or not target:
        raise ValueError("窗口缺少条件或目标音符")
    seq = prefix(record, task) + encode_events(condition) + [tid("TARGET")]
    target_start = len(seq)
    seq += encode_events(target) + [tid("EOS")]
    return {"tokens": seq, "target_start": target_start, "task": task, "song_id": record["song_id"]}

def decode_event(ids):
    if len(ids) != 5:
        raise ValueError("音符事件需要五个音乐token")
    names = [TOKENS[i] for i in ids]
    for name, expected in zip(names, ("POS_", "TRACK_", "PITCH_", "DUR_", "VEL_")):
        if not name.startswith(expected):
            raise ValueError("音乐token顺序错误")
    pos, track, pitch, dur, vel = [int(n.rsplit("_", 1)[1]) for n in names]
    return pos, track, pitch, dur, vel * 8 + 4

def grammar(phase, *, min_pos, length, track_ids, notes_so_far, current=None):
    """Only constrain MIDI validity; pitches/rhythm are selected by learned logits."""
    if phase == 0:
        allowed = [tid(f"POS_{i}") for i in range(min_pos, length)]
        if notes_so_far:
            allowed += [tid("EOS")]
        return allowed
    if phase == 1:
        return [tid(f"TRACK_{i}") for i in track_ids]
    if phase == 2:
        return [tid(f"PITCH_{i}") for i in range(128)]
    if phase == 3:
        return [tid(f"DUR_{i}") for i in range(1, length - current[0] + 1)]
    return [tid(f"VEL_{i}") for i in range(16)]
