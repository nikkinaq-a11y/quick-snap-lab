"""Camera-relative flash geometry from an aligned relative-depth image.

The supplied grayscale map is *not* metric depth. The near/far anchors and
diagonal field of view are assumptions. Normals are computed from the resulting
approximate pinhole surface; no hidden geometry, cast shadows or BRDF recovery.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

def resize_float(field, shape):
    field=np.asarray(field,dtype=np.float32)
    if tuple(field.shape)==tuple(shape):
        return field.copy()
    return np.asarray(Image.fromarray(field).resize((shape[1],shape[0]),Image.Resampling.BILINEAR),dtype=np.float32)

def relative_to_z(relative, near, far, mode=0):
    """Mode 0: white is near, inverse-depth interpolation.
    Mode 1: white is far, linear-distance interpolation.
    """
    near=float(np.clip(near,.7,8))
    far=max(near+.2,float(np.clip(far,1,20)))
    d=np.clip(np.nan_to_num(np.asarray(relative,dtype=np.float32),nan=.5),0,1)
    if int(mode)==1:
        return near+(far-near)*d
    return 1/(1/far+(1/near-1/far)*d)

def geometry_from_z(z, diagonal_fov=84, normal_strength=.6):
    """Return (incident light relative to 1.5m, normals, normal reliability).

    The flash is offset slightly from the camera. Surface coordinates use
    x-right, y-down, z-forward; visible normals generally face negative z.
    The analytic derivatives include perspective rather than treating depth
    as a simple height map. At large discontinuities reduce normal influence.
    """
    z=np.maximum(np.asarray(z,dtype=np.float32),.1)
    h,w=z.shape
    focal=.5*np.hypot(w,h)/np.tan(np.deg2rad(np.clip(diagonal_fov,40,110))/2)
    u=(np.arange(w,dtype=np.float32)+.5-w/2)/focal
    v=((np.arange(h,dtype=np.float32)+.5-h/2)/focal)[:,None]
    # Estimate normals on a slightly denoised surface while keeping original
    # depth for distance. Strong depth discontinuities are unreliable.
    sigma=max(.65,min(h,w)*.0012)
    sm=gaussian_filter(z,sigma=sigma,mode="nearest")
    dx=np.gradient(sm,axis=1) if w>1 else np.zeros_like(sm)
    dy=np.gradient(sm,axis=0) if h>1 else np.zeros_like(sm)
    nz=-(sm/focal+u*dx+v*dy)
    norm=np.sqrt(dx*dx+dy*dy+nz*nz)
    nx=dx/np.maximum(norm,1e-8); ny=dy/np.maximum(norm,1e-8); nz=nz/np.maximum(norm,1e-8)
    # Flash approximately 3.5 cm right and 2.5 cm above the optical center.
    lx=.035-u*z; ly=-.025-v*z; lz=-z
    distance2=lx*lx+ly*ly+lz*lz
    cosine=np.clip((nx*lx+ny*ly+nz*lz)/np.sqrt(distance2),0,1)
    # Reject uncertain normals at occlusion boundaries. No artificial dark
    # contour from a depth jump standing in for a continuous surface.
    rawdx=np.gradient(z,axis=1) if w>1 else np.zeros_like(z)
    rawdy=np.gradient(z,axis=0) if h>1 else np.zeros_like(z)
    step=np.maximum(np.abs(rawdx),np.abs(rawdy))/np.maximum(z,.1)
    # The derivative smoothing footprint can reach beyond the actual depth
    # discontinuity: dilate the uncertainty into that footprint.
    edge_radius=int(np.ceil(max(3*sigma,min(h,w)*.020)))
    step=maximum_filter(step,size=2*edge_radius+1,mode="nearest")
    t=np.clip((step-.012)/(.045-.012),0,1)
    confidence=1-t*t*(3-2*t)
    # At uncertain boundaries fall back to a front-facing normal rather
    # than a cosine of 1 (which would create a bright outline off-center).
    front_cosine=np.clip(z/np.sqrt(distance2),0,1)
    reliable_cosine=confidence*cosine+(1-confidence)*front_cosine
    angle=1-np.clip(normal_strength,0,1)*(1-reliable_cosine)
    incident=np.clip(2.25/distance2,0,4)*angle
    return incident.astype(np.float32),np.stack([nx,ny,nz],axis=-1).astype(np.float32),confidence.astype(np.float32)

def relative_flash_field(relative, output_shape, near=1.5, far=5.0, mode=0, diagonal_fov=84, normal_strength=.6):
    """Render relative geometry at a stable, bounded working resolution."""
    h,w=output_shape[:2]
    scale=min(1,1250/max(h,w))
    work_shape=(max(1,round(h*scale)),max(1,round(w*scale)))
    rel=resize_float(relative,work_shape)
    z=relative_to_z(rel,near,far,mode)
    incident,_,_=geometry_from_z(z,diagonal_fov,normal_strength)
    return resize_float(incident,(h,w))

def normal_visualization(z, diagonal_fov=84):
    _,normals,confidence=geometry_from_z(z,diagonal_fov,1)
    # Facing camera is blue. Desaturate uncertain boundary normals.
    vis=normals.copy();vis[...,2]*=-1
    vis=(vis+1)/2
    vis=vis*confidence[...,None]+.5*(1-confidence[...,None])
    return np.rint(np.clip(vis,0,1)*255).astype(np.uint8)
