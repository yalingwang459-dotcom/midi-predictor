"""Causal three-step pitch-history exposure; source rhythm is deliberately retained."""
import torch


def generated_pitch_history(model,x,y,steps=3):
    if steps<1 or steps>8:raise ValueError('Invalid exposure horizon')
    lengths=(x[:,:,2]>0).sum(-1)
    if (lengths<=steps).any():raise ValueError('Need a nonempty unchanged prefix')
    augmented=x.clone();targets=y.clone();idx=torch.arange(len(x),device=x.device)
    actual_target=x[idx,lengths-1,0]+y[:,0]-127
    was_training=model.training;changed=0
    try:
        model.eval()
        for offset in range(steps):
            end=lengths-steps+offset
            prefix=augmented.clone();prefix[torch.arange(64,device=x.device)[None,:]>=end[:,None]]=0
            with torch.no_grad():pred=model(prefix)[0].argmax(-1)-127
            previous=augmented[idx,end-1,0];pitch=previous+pred
            if ((pitch<0)|(pitch>127)).any():raise ValueError('Model emitted invalid MIDI pitch')
            changed+=int((pitch!=x[idx,end,0]).sum())
            augmented[idx,end,0]=pitch;augmented[idx,end,1]=pitch-previous+127
    finally:model.train(was_training)
    targets[:,0]=actual_target-augmented[idx,lengths-1,0]+127
    return augmented,targets,dict(histories=len(x),generated_notes=len(x)*steps,changed_notes=changed,
                                 changed_last_notes=int((augmented[idx,lengths-1,0]!=x[idx,lengths-1,0]).sum()))
