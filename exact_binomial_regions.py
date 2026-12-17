#!/usr/bin/env python3
"""Finite-alphabet confidence bounds using simultaneous exact binomial intervals."""
import numpy as np
from scipy.special import rel_entr
from scipy.stats import beta
from calibrated_environments import BITS, OTHER, K, DELTA, divergences, binary_kl


def intervals(counts, n, failure):
    counts=np.asarray(counts)
    lower=np.where(counts==0,0,beta.ppf(failure/2,counts,n-counts+1))
    upper=np.where(counts==n,1,beta.ppf(1-failure/2,counts+1,n-counts))
    return lower,upper


def exact_upper_divergences(counts, n):
    """Split delta equally across cell-law and context-law confidence events."""
    lo,hi=intervals(counts,n,DELTA/(2*K*8))
    vertices=[]
    for i,ids in enumerate(OTHER):
        endpoints=np.where(BITS,hi[ids],lo[ids])
        free=1-endpoints.sum(axis=1)
        feasible=(free>=lo[i]-2e-14)&(free<=hi[i]+2e-14)
        v=np.empty((int(feasible.sum()),8))
        v[:,ids]=endpoints[feasible]
        v[:,i]=np.maximum(0,free[feasible])
        vertices.append(v)
    vertices=np.concatenate(vertices)
    assert len(vertices)>0
    assert np.max(np.abs(vertices.sum(axis=1)-1))<1e-12
    assert np.max(np.maximum(lo-vertices,vertices-hi))<1e-12
    mechanism=float(divergences(vertices)[:,1].max())
    qlo,qhi=intervals(np.array([counts[:4].sum()]),n,DELTA/(2*K))
    context=max(binary_kl(float(qlo[0]),.5),binary_kl(float(qhi[0]),.5))
    return np.array([context,mechanism])+1e-10,len(vertices)
