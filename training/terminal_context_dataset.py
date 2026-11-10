"""Whole-source END and actual continuation examples, no synthetic musical rules."""
import re
from .learned_score_end import terminal_example
from .grace_notation import encode_written_events,next_attack_rows
from .observed_meter import timing_trace
from .adjacent_written_attack import adjacent_features

RETURN_DIRECTIVE=re.compile(r'\bda\s+capo\b|\bdal\s+segno\b|\bD\s*\.\s*C\s*\.|\\(?:fine|dalSegno|daCapo|segno|coda)\b',re.I)
def return_directives(text):
    return [dict(start=m.start(),text=m.group()) for m in RETURN_DIRECTIVE.finditer(text)]

def full_terminal_dataset(events,work,line,group):
    end=terminal_example(events,work,line);rows,tokens,trace=next_attack_rows(events,work,line,include_silence=True);tv,sv,_=timing_trace(tokens,trace);examples=[]
    for rank,row in enumerate(rows):
        p=row['source_previous_event_index'];s=max(0,p-63);context=row['observed'];view=[a+b+[0. if t['pitch'] is None else t['pitch']/127.] for a,b,t in zip(adjacent_features(context),tv[s:p+1],context)];examples.append(dict(work=work,line=line,split_group=group,label=0,source_previous_event_index=p,source_target_event_index=row['source_target_event_index'],attacks_to_terminal=len(rows)-rank,near_end=len(rows)-rank<=32,observed=context,view=view,timing=tv[s:p+1],state=sv[p]))
    examples.append(dict(work=work,line=line,split_group=group,label=1,source_previous_event_index=end['row']['source_previous_event_index'],source_target_event_index=None,attacks_to_terminal=0,near_end=False,observed=end['row']['observed'],view=end['view'],timing=end['timing'],state=end['state']))
    return examples,end
