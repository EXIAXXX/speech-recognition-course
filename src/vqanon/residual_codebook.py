"""Additional discrete residual capacity for a diagnostic, not paper default."""
import torch


def nearest_indices(vectors,centers,chunk=4096):
    if vectors.ndim!=2 or centers.ndim!=2 or vectors.size(1)!=centers.size(1):
        raise ValueError('Matching [items,channels] and [codes,channels] required')
    if not torch.isfinite(vectors).all() or not torch.isfinite(centers).all():raise ValueError('Finite vectors required')
    indices=[]
    for value in vectors.split(chunk):
        distance=value.square().sum(1,keepdim=True)+centers.square().sum(1)[None]-2*value@centers.T
        indices.append(distance.argmin(1))
    return torch.cat(indices)


@torch.no_grad()
def fit_residual_codebook(vectors,num_codes=512,iterations=24,seed=1023):
    if vectors.ndim!=2 or len(vectors)<num_codes or num_codes<1 or iterations<1:raise ValueError('Enough fit-train vectors required')
    generator=torch.Generator(device=vectors.device).manual_seed(seed)
    centers=vectors[torch.randperm(len(vectors),generator=generator,device=vectors.device)[:num_codes]].clone()
    history=[]
    for _ in range(iterations):
        indices=nearest_indices(vectors,centers)
        totals=torch.zeros_like(centers).index_add_(0,indices,vectors)
        counts=torch.bincount(indices,minlength=num_codes)
        used=counts>0
        centers[used]=totals[used]/counts[used,None]
        history.append(float((vectors-centers[indices]).square().mean()))
    return centers,history


def quantize_residual(continuous,first_stage,centers):
    """Inputs [channels,time] on original20ms code grid; no target features."""
    if continuous.shape!=first_stage.shape or continuous.ndim!=2:raise ValueError('Matching code grids required')
    residual=(continuous-first_stage).T
    indices=nearest_indices(residual,centers)
    return first_stage+centers[indices].T,indices
