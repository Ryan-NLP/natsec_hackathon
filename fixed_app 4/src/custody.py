import numpy as np
def compute_custody(tracker, fused):
    pos_cov=tracker.P[:2,:2]; cov_size=float(np.linalg.det(pos_cov)); uncertainty_penalty=1.0/(1.0+np.log1p(cov_size)); recent_support=np.exp(-0.6*tracker.time_since_update)
    if fused is None: fusion_conf=agreement=support=0.0
    else: fusion_conf=fused['confidence']; agreement=fused['agreement']; support=min(1.0,len(fused['supporting_sensors'])/4.0)
    C=0.30*fusion_conf+0.25*uncertainty_penalty+0.20*recent_support+0.15*agreement+0.10*support
    C=float(np.clip(C,0.0,1.0)); status='maintained' if C>0.75 else 'degraded' if C>0.40 else 'lost'
    return {'score':C,'status':status,'cov_size':cov_size,'recent_support':recent_support,'fusion_conf':fusion_conf,'agreement':agreement}
