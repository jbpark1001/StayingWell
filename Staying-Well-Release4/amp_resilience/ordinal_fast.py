"""Analytic-gradient implementation of the proportional odds model for resampling."""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
def fit(y,x):
 _,k,n=np.unique(y,return_inverse=True,return_counts=True)
 m=len(n)-1
 def f(t,ret=False):
  cuts=np.r_[-np.inf,t[3:],np.inf]
  eta=x@t[:3]
  u=expit(cuts[k+1]-eta); l=expit(cuts[k]-eta)
  if ret:return u+l-1
  w=1/(u-l)
  grad=np.bincount(k,weights=u*(1-u)*w,minlength=m+1)[:-1]-np.bincount(k,weights=l*(1-l)*w,minlength=m+1)[1:]
  return -np.log(u-l).sum(),np.r_[x.T@(1-u-l),-grad]
 init=np.r_[np.zeros(3),logit(n.cumsum()[:-1]/len(y))]
 def fun(t,ret=False):
  b=t.copy(); b[4:]=np.exp(t[4:]); b[3:]=b[3:].cumsum()
  if ret:return f(b,True)
  v,h=f(b);h[3:]=h[3:][::-1].cumsum()[::-1];h[4:]*=np.exp(t[4:])
  return v,h
 init[4:]=np.log(np.diff(init[3:]))
 a=minimize(fun,init,jac=True,method='BFGS',tol=1e-5)
 if abs(a.jac).max()>=.001: raise RuntimeError(str(a.message))
 return fun(a.x,True)

def residuals(y,x):
    X=((x-x.mean())/x.std()).to_numpy()
    return fit(y.to_numpy(),X)
