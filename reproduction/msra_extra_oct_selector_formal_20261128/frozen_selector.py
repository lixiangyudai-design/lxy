"""Frozen label-free selector with portable FP64 readout."""
import numpy as np
from threadpoolctl import threadpool_limits


def features(base, view, regions, counts, offsets):
    chosen=np.flatnonzero(counts>=2)
    rows=[]; images=[]
    for i in chosen:
        lo,hi=offsets[i:i+2]
        views=view[lo:hi].astype(float)
        gaps=views[:,3]-views[:,2]
        rows.append([float(base[i,3])-float(base[i,2]),gaps[0],gaps[1:].mean(),hi-lo])
        images.append(regions[lo+1:hi].astype(float).mean(0).mean(0))
    return chosen, np.asarray(rows,dtype=float).reshape(-1,4), np.asarray(images,dtype=float).reshape(-1,768)


def decision(coeff,s,g):
    with threadpool_limits(limits=4):
        comps=coeff['components']
        pc=g@comps.T-coeff['pca_mean']@comps.T
        x=np.column_stack([s,pc])
        return ((x-coeff['scaler_mean'])/coeff['scaler_scale'])@coeff['weight']+coeff['bias']


def select(coeff,base,rank,view,regions,counts,offsets):
    ix,s,g=features(base,view,regions,counts,offsets)
    signed=decision(coeff,s,g)
    eligible=np.zeros(len(base),dtype=bool)
    switch=np.zeros(len(base),dtype=bool)
    scores=np.full(len(base),np.nan)
    scores[ix]=signed
    eligible[ix]=(base[ix].argmax(1)==2)&(rank[ix].argmax(1)==3)
    switch[ix]=eligible[ix]&(signed>0)
    result=base.copy(); result[switch]=rank[switch]
    return result,eligible,switch,scores
