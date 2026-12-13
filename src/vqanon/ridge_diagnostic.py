"""Train-only standardized ridge diagnostics for frozen representations."""
import torch
import torch.nn.functional as F


def temporal_features(value,radius=1):
    if value.ndim!=2 or radius<0:raise ValueError('Use channels,time and nonnegative radius')
    padded=F.pad(value,(radius,radius),mode='replicate')
    return torch.cat([padded[:,j:j+value.size(-1)] for j in range(2*radius+1)],dim=0)


def ridge_solve(xx,xy,penalty=.01):
    """xx/xy are mean moments of standardized inputs, last column intercept."""
    regularizer=torch.eye(xx.size(0),device=xx.device,dtype=xx.dtype)*penalty
    regularizer[-1,-1]=0
    return torch.linalg.solve(xx+regularizer,xy)


def standardized_design(raw,mean,std):
    features=(raw-mean)/std.clamp_min(.1)
    return torch.cat((features,torch.ones_like(features[:,:1])),dim=1)
