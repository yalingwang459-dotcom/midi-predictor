"""Symmetric two-task projection on shared parameters only."""
import torch

def project_pair(a,b):
 dot=torch.dot(a,b)
 if dot>=0:return a+b,False
 aa=torch.dot(a,a);bb=torch.dot(b,b)
 if aa<=0 or bb<=0:raise ValueError('Negative dot requires nonzero tasks')
 return a+b-dot/bb*b-dot/aa*a,True
