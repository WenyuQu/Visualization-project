"""Continuous display samples without changing the fitted model's 1 ms RNG steps (ported unchanged)."""
from __future__ import annotations
import copy
import numpy as np
DT = .001
FIELDS = ('edge','position','rho','theta','ids')

class RecordedRNG:
    def __init__(self, original):
        self.original=original
        self.reset()
    def reset(self):
        self.values=[];self.theta=None;self.count=None
    def poisson(self,*args,**kwargs):
        self.count=self.original.poisson(*args,**kwargs)
        return self.count
    def random(self,*args,**kwargs):
        value=self.original.random(*args,**kwargs)
        self.values.append(value.copy())
        return value
    def uniform(self,*args,**kwargs):
        self.theta=self.original.uniform(*args,**kwargs)
        return self.theta

class DisplaySampler:
    """Evaluate original within-step births, exits and volume-coordinate advection."""
    def __init__(self,model):
        if abs(model.t)>1e-12:raise ValueError('Sampler requires a fresh model at t=0.')
        self.model=model
        self.model.rng=RecordedRNG(model.rng)
        self.interval=-1
        self.last_time=0.
    def _next_interval(self):
        m=self.model
        self.old={key:getattr(m,key).copy() for key in FIELDS}
        first=m.next_id;m.rng.reset();m.advance(DT)
        choose,rho_u,age_u=m.rng.values
        self.birth=dict(edge=m.supported[np.searchsorted(m.source_cdf,choose)],rho=np.sqrt(1-np.sqrt(1-rho_u)),theta=m.rng.theta.copy(),ids=np.arange(first,first+m.rng.count),age_at_end=age_u*DT)
        self.interval+=1
    def sample(self,time_s:float):
        if time_s<self.last_time-1e-12:raise ValueError('Display sampling cannot go backwards.')
        interval=int(np.floor(time_s/DT+1e-10))
        while self.interval<interval:self._next_interval()
        elapsed=max(0.,time_s-interval*DT)
        if elapsed<1e-12:elapsed=0.
        m=self.model;old=self.old;born=self.birth
        pos=old['position']+2*m.absq[old['edge']]*(1-old['rho']**2)*elapsed
        keep=pos<m.vol[old['edge']]
        age=elapsed-(DT-born['age_at_end'])
        new_pos=2*m.absq[born['edge']]*(1-born['rho']**2)*age
        active=(age>=0)&(new_pos<m.vol[born['edge']])
        state=copy.copy(m)
        for key in ('edge','rho','theta','ids'):
            setattr(state,key,np.r_[old[key][keep],born[key][active]])
        state.position=np.r_[pos[keep],new_pos[active]]
        state.t=float(time_s)
        self.last_time=time_s
        return state
