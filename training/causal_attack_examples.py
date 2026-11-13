"""Research-only next-attack examples; future tie lengths stay exclusively labels."""
import copy
from fractions import Fraction as Q
from .causal_tie_attacks import causal_tie_attacks

def next_attack_examples(events,work):
    contract=causal_tie_attacks(events);tokens=contract['tokens'];trace=contract['trace']
    attacks=contract['attack_indices'];continuations=set(contract['continuation_indices']);rows=[]
    for current,target in zip(attacks,attacks[1:]):
        a,b=trace[current],trace[target]
        # Inputs end at the observed attack, not at its future tie continuation.
        observed=copy.deepcopy(tokens[max(0,current-63):current+1])
        target_token=copy.deepcopy(tokens[target]);target_label=dict(pitch=target_token['pitch'],role=target_token['role'],first_written_duration_quarters=target_token['written_duration_quarters'])
        chain=[target];j=target+1
        while j in continuations:chain.append(j);j+=1
        # A terminal outgoing tie with no successor is incomplete, not a short note.
        incomplete=bool(j==len(tokens) and contract['pending_tie_at_prefix_end'])
        target_label['notated_total_tied_duration_quarters']=None if incomplete else str(sum((Q(trace[i]['duration_quarters']) for i in chain),Q(0)))
        timing=None;status='unsupported_grace_timing'
        if not a['is_grace'] and not b['is_grace']:
            silence=[i for i in range(current+1,target) if trace[i]['kind'] in ('rest','skip','multirest')]
            timing=dict(next_attack_onset_delta_quarters=str(Q(b['onset_quarters'])-Q(a['onset_quarters'])),
                        intervening_notated_silence_quarters=str(sum((Q(trace[i]['duration_quarters']) for i in silence),Q(0))))
            status='ordinary_written_timing'
        rows.append(dict(canonical_work=work,observed=observed,target=target_label,target_timing=timing,status=status,
                         source_current_index=current,source_target_index=target,target_tie_chain_indices=chain,
                         training_admitted=False))
    return dict(rows=rows,raw_events=copy.deepcopy(events),training_ready=False,
                final_attack_censored=True,scope='No source admission or legacy-loader compatibility claimed. Notated silence differs from onset delta; grace performance timing remains unsupported.')
