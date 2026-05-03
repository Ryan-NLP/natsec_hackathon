import numpy as np
def make_heatmap(tracker, grid_n=50, world_size=100):
    xs=np.linspace(0,world_size,grid_n); ys=np.linspace(0,world_size,grid_n); X,Y=np.meshgrid(xs,ys); points=np.stack([X.ravel(),Y.ravel()],axis=1)
    mean=tracker.x[:2]; cov=tracker.P[:2,:2]+np.eye(2)*1e-6; inv_cov=np.linalg.inv(cov); diff=points-mean
    mahal=np.sum((diff@inv_cov)*diff,axis=1); p_target=np.exp(-0.5*mahal)
    center=np.array([50.0,50.0]); dist_center=np.linalg.norm(points-center,axis=1); p_detect=0.35+0.65*np.exp(-dist_center/80.0)
    score=p_target*p_detect; score=score/(score.max()+1e-9)
    return X,Y,score.reshape(grid_n,grid_n)
