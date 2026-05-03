import numpy as np
class KalmanTracker:
    def __init__(self):
        self.x=np.array([15.0,20.0,0.0,0.0]); self.P=np.diag([20.0,20.0,10.0,10.0]); self.Q=np.diag([0.25,0.25,0.6,0.6]); self.H=np.array([[1,0,0,0],[0,1,0,0]]); self.I=np.eye(4); self.time_since_update=0
    def predict(self, dt=1.0):
        F=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]])
        self.x=F@self.x; self.P=F@self.P@F.T+self.Q; self.time_since_update+=1
        return self.x.copy(), self.P.copy()
    def update(self, fused):
        if fused is None: return self.x.copy(), self.P.copy()
        z=fused['z']; R=fused['R']; y=z-self.H@self.x; S=self.H@self.P@self.H.T+R; K=self.P@self.H.T@np.linalg.inv(S)
        self.x=self.x+K@y; self.P=(self.I-K@self.H)@self.P; self.time_since_update=0
        return self.x.copy(), self.P.copy()
