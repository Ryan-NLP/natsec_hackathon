import numpy as np
from .config import ACTIONS
class ContextualThompsonBandit:
    def __init__(self,n_features=5,seed=21):
        self.rng=np.random.default_rng(seed); self.n_features=n_features; self.A={a:np.eye(n_features) for a in ACTIONS}; self.b={a:np.zeros(n_features) for a in ACTIONS}; self.last_action=None; self.last_context=None
    def featurize(self,custody,tracker):
        cov_trace=np.trace(tracker.P[:2,:2]); return np.array([1.0,custody['score'],min(1.0,cov_trace/500.0),min(1.0,tracker.time_since_update/20.0),1.0 if custody['status']=='lost' else 0.0])
    def choose(self,custody,tracker):
        x=self.featurize(custody,tracker); sampled_values={}
        for a in ACTIONS:
            A_inv=np.linalg.inv(self.A[a]); theta_hat=A_inv@self.b[a]; theta_sample=self.rng.multivariate_normal(theta_hat,A_inv); sampled_values[a]=float(theta_sample@x)
        action=max(sampled_values,key=sampled_values.get); self.last_action=action; self.last_context=x; return action,sampled_values
    def update(self,reward):
        if self.last_action is None: return
        a=self.last_action; x=self.last_context; self.A[a]+=np.outer(x,x); self.b[a]+=reward*x
