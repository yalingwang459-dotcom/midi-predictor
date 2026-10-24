"""Train-only observed-run unlikelihood; never ban legitimate same-pitch targets."""
import torch


def repeated_context(x):
    lengths=(x[:,:,2]>0).sum(-1);idx=torch.arange(len(x),device=x.device)
    return (lengths>=2)&(x[idx,(lengths-1).clamp_min(0),0]==x[idx,(lengths-2).clamp_min(0),0])


def repeat_unlikelihood(logits,x,y):
    # Only actual negative targets. Average over the whole batch to avoid amplifying rare cases.
    eligible=repeated_context(x)&(y[:,0]!=127)
    scores=logits.float()
    alternatives=torch.cat((scores[:,:127],scores[:,128:]),-1)
    penalty=torch.logsumexp(scores,-1)-torch.logsumexp(alternatives,-1)
    return (penalty*eligible).mean()


def repeat_diagnostics(model,data):
    x,y,*_=data;mask=repeated_context(x);pred=[];probs=[];model.eval()
    with torch.inference_mode():
        for i in range(0,len(x),256):
            z=model(x[i:i+256])[0];pred.extend(z.argmax(-1).tolist());probs.extend(z.softmax(-1)[:,127].tolist())
    pred=torch.tensor(pred);prob=torch.tensor(probs);truth=y[:,0]==127;guess=pred==127
    def subset(m):
        n=int(m.sum());pos=int((m&truth).sum());neg=n-pos
        return dict(examples=n,true_repeat=pos,true_change=neg,predicted_repeat=int((m&guess).sum()),
                    false_repeat=int((m&guess&~truth).sum()),missed_repeat=int((m&~guess&truth).sum()),
                    pitch_accuracy=float((pred[m]==y[m,0]).float().mean()) if n else None,
                    repeat_brier=float(((prob[m]-truth[m].float())**2).mean()) if n else None)
    return dict(all=subset(torch.ones(len(x),dtype=torch.bool)),after_repeated_context=subset(mask))
