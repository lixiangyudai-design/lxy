"""Isolated author-equation core. No search, datasets, model imports or optimizers.

Reference: ybendou/ProKeR commit f2ecb3d2a0d7e0993f977e550286b34f06015edb,
trainers/proker.py. Explicit adaptation: FP64 CPU algebra, externally supplied
baseline scores instead of an assumed CLIP text-weight matrix.
"""
from dataclasses import dataclass
import torch

@torch.no_grad()
def normalized_copy(x):
 if x.ndim!=2 or not torch.isfinite(x).all():raise ValueError('Finite two-dimensional features required')
 v=x.detach().to(device='cpu',dtype=torch.float64).clone();n=torch.linalg.vector_norm(v,dim=1,keepdim=True)
 if not (n>0).all():raise ValueError('Zero-norm feature')
 return v/n

@torch.no_grad()
def kernel(x,y,beta):
 if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=y.shape[1] or beta<=0:raise ValueError('Kernel interface mismatch')
 if x.dtype!=torch.float64 or y.dtype!=torch.float64 or x.device.type!='cpu' or y.device.type!='cpu':raise ValueError('Explicit normalized FP64 CPU input required')
 if not torch.allclose(x.norm(dim=1),torch.ones(len(x),dtype=x.dtype),atol=1e-12,rtol=0) or not torch.allclose(y.norm(dim=1),torch.ones(len(y),dtype=y.dtype),atol=1e-12,rtol=0):raise ValueError('Features must be normalized copies')
 return torch.exp(-float(beta)*(1-x@y.T))

@dataclass
class EvidenceSolution:
 support:torch.Tensor
 coefficients:torch.Tensor
 beta:float
 author_lambda:float

@torch.no_grad()
def solve_author_equation(support,one_hot,baseline_support,beta=1.,author_lambda=.5):
 if author_lambda<=0:raise ValueError('Positive lambda required')
 s=normalized_copy(support);y=one_hot.detach().double().cpu();b=baseline_support.detach().double().cpu()
 if y.shape!=b.shape or y.ndim!=2 or y.shape[0]!=len(s) or not torch.isfinite(y).all() or not torch.isfinite(b).all():raise ValueError('Target/base alignment mismatch')
 if not ((y==0)|(y==1)).all() or not torch.equal(y.sum(1),torch.ones(len(y),dtype=y.dtype)):raise ValueError('One-hot targets required')
 k=kernel(s,s,beta);a=torch.eye(len(s),dtype=torch.float64)+k/author_lambda
 c=torch.linalg.solve(a,y-b)
 if not torch.isfinite(c).all():raise ValueError('Nonfinite solution')
 return EvidenceSolution(s,c,float(beta),float(author_lambda)),dict(matrix=a,kernel=k,residual=y-b)

@torch.no_grad()
def readout(solution,query,baseline_query):
 q=normalized_copy(query);b=baseline_query.detach().cpu()
 if q.shape[1]!=solution.support.shape[1] or b.shape!=(len(q),solution.coefficients.shape[1]) or not torch.isfinite(b).all():raise ValueError('Query/base alignment mismatch')
 correction=kernel(q,solution.support,solution.beta)@solution.coefficients
 # Return score type unchanged. No Softmax, class weighting, threshold or clipping.
 result=(b.double()+correction).to(b.dtype)
 if not torch.isfinite(result).all():raise ValueError('Nonfinite readout')
 return result
