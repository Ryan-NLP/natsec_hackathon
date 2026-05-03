import numpy as np
def fuse_detections(detections):
    if len(detections)==0: return None
    precision_sum=np.zeros((2,2)); weighted_sum=np.zeros(2)
    for d in detections:
        R_inv=np.linalg.inv(d['R']); precision_sum += R_inv; weighted_sum += R_inv @ d['z']
    R_fused=np.linalg.inv(precision_sum); z_fused=R_fused @ weighted_sum
    if len(detections)==1: agreement=0.45
    else:
        scores=[]
        for i in range(len(detections)):
            for j in range(i+1,len(detections)):
                zi,zj=detections[i]['z'],detections[j]['z']; S=detections[i]['R']+detections[j]['R']
                d2=(zi-zj).T @ np.linalg.inv(S) @ (zi-zj); scores.append(np.exp(-0.5*d2))
        agreement=float(np.mean(scores))
    return {'z':z_fused,'R':R_fused,'supporting_sensors':[d['sensor'] for d in detections],'confidence':min(1.0,0.25*len(detections)+0.5*agreement),'agreement':agreement}
