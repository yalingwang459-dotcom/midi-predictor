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


def trajectory_pattern_summary(labels):
    """Separate touching attacks from pitch order across rests; never label quality.

    Attack order describes the supplied sequence even over long rests; gap
    metadata must remain visible so this is not called one sustained phrase.
    Identical transition tokens count transitions, not notes or held durations.
    """
    touching = repetition_runs(labels)
    without_gaps = [[row[0], 0, row[2], row[3]] for row in labels]
    order = repetition_runs(without_gaps)
    transitions = [(int(row[0])-127, int(row[1]), int(row[2])) for row in labels[1:]]
    longest = run = 0
    previous = None
    for token in transitions:
        run = run+1 if token == previous else 1
        longest = max(longest, run)
        previous = token
    gaps = [int(row[1]) for row in labels[1:]]
    return dict(touching=touching, attack_order=order,
                positive_gaps_between_attacks=sum(g>0 for g in gaps),
                maximum_gap_ticks=max(gaps,default=0),
                total_gap_ticks=sum(gaps),
                identical_interval_gap_duration_transition_run=longest)
