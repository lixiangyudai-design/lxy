from fractions import Fraction as F
import math

def weight_interval(f,o,y):
    L=F(0);U=F(1);lc=uc=True;valid=True
    for k in range(4):
        if k==y:continue
        A=F(float(o[y]))-F(float(o[k]));B=F(float(f[y]))-F(float(f[k]))-A;closed=k>y
        if B==0:
            if A<0 or (A==0 and not closed):valid=False
        else:
            root=-A/B
            if B>0:
                if root>L:L=root;lc=closed
                elif root==L:lc=lc and closed
            else:
                if root<U:U=root;uc=closed
                elif root==U:uc=uc and closed
    return L,U,lc,uc,valid and (L<U or (L==U and lc and uc))

def logit(w):
    if w<=0:return -math.inf
    if w>=1:return math.inf
    z=w/(1-w);return math.log(z.numerator)-math.log(z.denominator)
