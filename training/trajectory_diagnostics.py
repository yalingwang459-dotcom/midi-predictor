"""Offline structural diagnostics; flags are not musical preference labels."""

def repetition_runs(labels):
    """Count touching attacks inside a trajectory (never the preceding prefix).

    Each label is relative pitch +127, gap, duration, velocity. Held notes are
    single events; a positive gap breaks runs. No pitches or events are edited.
    """
    if not labels:
        return dict(same_pitch=0, alternating_pitch=0)
    same = best_same = 1
    alternate = best_alternate = 1
    previous_delta = None
    for row in labels[1:]:
        delta, gap = int(row[0]) - 127, int(row[1])
        if gap == 0 and delta == 0:
            same += 1
        else:
            same = 1
        best_same = max(best_same, same)
        if gap == 0 and delta != 0:
            alternate = alternate + 1 if previous_delta == -delta else 2
            previous_delta = delta
        else:
            alternate = 1
            previous_delta = None
        best_alternate = max(best_alternate, alternate)
    return dict(same_pitch=best_same, alternating_pitch=best_alternate)
