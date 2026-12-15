"""Fixed fit-only decision constraints; auxiliary QP variables are not model weights."""
import numpy as np
from scipy.optimize import linprog, minimize, nnls
import torch
from torch.nn import functional as F

def affine32(x, theta):
    with torch.inference_mode():
        return F.linear(torch.as_tensor(x.copy(), dtype=torch.float32),
                        torch.as_tensor(theta[:8].copy(), dtype=torch.float32).reshape(1,8),
                        torch.as_tensor(theta[8:].copy(), dtype=torch.float32)).reshape(-1).numpy().copy()

class DecisionConstraints:
    def __init__(self, x, gains, start, missing, steps):
        self.X=x.astype(np.float32);self.gains=gains.astype(int)
        self.start=start.astype(np.float32);self.missing=missing.astype(bool);self.steps=steps
        self.V=np.column_stack((self.X.astype(float), np.ones(len(x))))
        self.S=self.gains[:,None]*self.V
        u=2.**-24;self.gamma=40*u/(1-40*u)
        self.raw_start=affine32(self.X,self.start)
        self.margin_start=self.gains*self.raw_start.astype(float)
        # Numerical floor: one FP32 ULP at the starting score scale, not a confidence target.
        self.eta=float(np.spacing(np.float32(max(1.,float(np.abs(self.raw_start).max())))))
        start_guard=self.S@self.start.astype(float)-self.gamma*np.abs(self.V)@np.abs(self.start.astype(float))-self.eta
        self.b0=np.where(self.missing,np.minimum(self.margin_start,start_guard),0.)
        self.A=np.vstack((np.column_stack((self.S,-self.gamma*np.abs(self.V))),
                          np.column_stack((np.eye(9),np.eye(9))),
                          np.column_stack((-np.eye(9),np.eye(9)))))
        self.seed=None

    def rhs(self, step):
        b=self.b0*(1-step/self.steps)
        return np.r_[b+self.eta,np.zeros(18)]

    def endpoint(self):
        # One LP obtains an arithmetic feasibility witness, never a deployed checkpoint.
        r=linprog(np.r_[np.zeros(9),np.ones(9)], A_ub=-self.A,
            b_ub=-self.rhs(self.steps),bounds=[(None,None)]*9+[(0,None)]*9,
            method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if r.success:self.seed=r.x.copy()
        return r

    def check(self, theta, step):
        scores=affine32(self.X,theta.astype(np.float32));signed=self.gains*scores.astype(float)
        b=self.b0*(1-step/self.steps)
        preserved=np.where(self.gains==1,scores>0,scores<=0)
        scheduled=bool((signed>=b).all())
        old_preserved=bool(preserved[~self.missing].all())
        terminal=bool(preserved.all()) if step==self.steps else None
        return dict(scheduled=scheduled,old_preserved=old_preserved,terminal_required_choices_correct=terminal,
                    min_schedule_slack=float((signed-b).min()),signed=signed,scores=scores,
                    unrecovered=int((~preserved[self.missing]).sum()))

    def project(self, proposed, step):
        assert self.seed is not None
        rhs=self.rhs(step)
        def fun(z):return .5*np.dot(z[:9]-proposed,z[:9]-proposed)
        def jac(z):return np.r_[z[:9]-proposed,np.zeros(9)]
        r=minimize(fun,self.seed.copy(),jac=jac,method='SLSQP',
                   constraints=[dict(type='ineq',fun=lambda z:self.A@z-rhs,jac=lambda z:self.A)],
                   options={'ftol':1e-12,'maxiter':500})
        point=r.x[:9].astype(np.float32)
        measured=self.check(point,step)
        slack=self.A@r.x-rhs
        active=np.flatnonzero(slack<=1e-7)
        residual=float('nan')
        if len(active):
            _,residual=nnls(self.A[active].T,jac(r.x),maxiter=5000)
        else:residual=float(np.linalg.norm(jac(r.x)))
        ok=bool(r.success and np.isfinite(r.x).all() and float(slack.min())>=-1e-9
                and measured['scheduled'] and measured['old_preserved']
                and (step!=self.steps or measured['terminal_required_choices_correct']))
        return point,dict(pass_all=ok,solver_success=bool(r.success),solver_message=str(r.message),
            iterations=int(r.nit),min_double_slack=float(slack.min()),KKT_stationarity_residual=float(residual),
            projection_distance=float(np.linalg.norm(point.astype(float)-proposed)),
            **{k:v for k,v in measured.items() if k not in ('signed','scores')})
