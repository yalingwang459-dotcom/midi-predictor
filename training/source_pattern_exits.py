"""Supervised replay indices from real source notes, not generated histories."""
def exit_kind(pitches,index):
 if index<3 or index+1>=len(pitches):return None
 q=pitches[index-3:index+1];n=pitches[index+1];d=[b-a for a,b in zip(q,q[1:])]
 if len(set(q))==1 and n!=q[-1]:return 'repeat_exit'
 if q[0]==q[2] and q[1]==q[3] and q[0]!=q[1] and n!=q[2]:return 'alternation_exit'
 if all(v>0 for v in d) and n<=q[-1]:return 'ascending_exit'
 if all(v<0 for v in d) and n>=q[-1]:return 'descending_exit'
 return None
