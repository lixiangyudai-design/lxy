"""Four fixed grid means of raw postnorm768-dimensional patch tokens."""
import torch
@torch.inference_mode()
def regions(tokens,grid=(32,32),register_tokens=4,prompt_tokens=1):
 h,w=grid;prefix=1+register_tokens
 assert h%2==0 and w%2==0 and tokens.shape[1:]==(prefix+h*w+prompt_tokens,768)
 patch=tokens[:,prefix:prefix+h*w].float().reshape(len(tokens),h,w,768)
 out=torch.stack([patch[:,a:a+h//2,b:b+w//2].mean((1,2)) for a in [0,h//2] for b in [0,w//2]],1)
 assert out.shape==(len(tokens),4,768) and torch.isfinite(out).all()
 return out
def unit():
 x=torch.zeros(1,1030,768);x[:,5:1029]=torch.arange(1024).reshape(1,1024,1);original=x.clone();a=regions(x)
 x[:,:5]=999999;x[:,1029:]=-999999;assert torch.equal(a,regions(x))
 assert a.shape==(1,4,768) and torch.equal(a.mean(1),original[:,5:1029].float().mean(1))
 return dict(status='SYNTHETIC_ONLY_PASS',shape=[1,4,768],no_class_head_projection=True,special_tokens_excluded=True,updates=0)
