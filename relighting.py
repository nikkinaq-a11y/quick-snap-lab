"""Reference-sampled additive shadow illumination in linear RGB.

A nearby patch of the same surface is a proxy for unshadowed reflectance.
This is a local illumination estimate, not a face reconstruction or retouch.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)


def _luma(rgb):
    return rgb @ LUMA


def _smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def additive_shadow_light(original, lit, regions, strength, flash_gain, tint, depth_incident=None):
    """Estimate additional light separately from the existing shadowed pixels.

    Shadow regions specify an oval target and a nearby reference point on the
    same material. Sample robust median RGB at the reference, estimate a
    low-frequency illumination deficit, and add only missing light. Fine,
    genuinely dark details receive less fill. Overlaps do not stack.
    """
    h,w = original.shape[:2]
    extra = np.zeros_like(original)
    if strength <= 0 or flash_gain <= 0:
        return extra
    for region in list(regions or [])[:24]:
        if not isinstance(region,dict) or region.get("kind") != "shadow":
            continue
        try:
            cx,cy,rx,ry,sx,sy = (float(region[k]) for k in ("x","y","rx","ry","ref_x","ref_y"))
            weight,meters = float(region.get("weight",1)),float(region.get("meters",1.5))
            if not all(np.isfinite(v) for v in (cx,cy,rx,ry,sx,sy,weight,meters)):
                continue
            if not (0<=sx<=1 and 0<=sy<=1 and 0<=cx<=1 and 0<=cy<=1 and rx>0 and ry>0):
                continue
        except (ValueError, TypeError, KeyError):
            continue
        rx,ry = np.clip(rx,.003,1.5)*w,np.clip(ry,.003,1.5)*h
        cx,cy,sx,sy = cx*w,cy*h,sx*w,sy*h
        # Keep the reference separate from the selected shadow itself.
        if ((sx-cx)/rx)**2+((sy-cy)/ry)**2 < 1.05**2:
            continue
        rad=max(1.5,min(rx,ry)*.40)
        a,b=max(0,int(sx-rad)),min(w,int(sx+rad)+1)
        c,d=max(0,int(sy-rad)),min(h,int(sy+rad)+1)
        yy,xx=np.ogrid[c:d,a:b]
        patch=(xx+.5-sx)**2+(yy+.5-sy)**2<=rad**2
        if not np.any(patch):
            continue
        ref=np.median(original[c:d,a:b][patch],axis=0)
        target=float(np.median(_luma(lit[c:d,a:b][patch])))
        ref_tinted=ref*tint
        ref_luma=float(_luma(ref_tinted))
        if ref_luma<=1e-5 or target<=1e-5:
            continue
        # Pad the crop for a spatially smooth estimate of the local baseline.
        sigma=max(.75,min(rx,ry)*.20)
        pad=4*sigma
        a,b=max(0,int(cx-1.15*rx-pad)),min(w,int(cx+1.15*rx+pad)+1)
        c,d=max(0,int(cy-1.15*ry-pad)),min(h,int(cy+1.15*ry+pad)+1)
        yy,xx=np.ogrid[c:d,a:b]
        dist=np.sqrt(((xx+.5-cx)/rx)**2+((yy+.5-cy)/ry)**2)
        mask=(1-_smoothstep(.50,1.15,dist))*np.clip(weight,0,1)
        y=_luma(original[c:d,a:b])
        baseline=gaussian_filter(_luma(lit[c:d,a:b]),sigma,mode="reflect")
        source_base=gaussian_filter(y,sigma,mode="reflect")
        # Protect eyelashes, pupils, nostrils and other dark high-frequency
        # structures based on local contrast, not absolute skin brightness.
        detail=_smoothstep(.20,.65,y/np.maximum(source_base,1e-6))
        if depth_incident is None:
            incident=(1.5/np.clip(meters,1,8))**2
        else:
            incident=depth_incident[c:d,a:b]
        amount=np.clip(strength,0,1)*(1-np.exp(-1.5*flash_gain*incident))
        deficit=np.maximum(target-baseline,0)
        # Do not raise a pixel already as bright as the neighboring reference.
        # Use a soft local ceiling on added luma, preserving its fine detail.
        headroom=np.maximum(target-_luma(lit[c:d,a:b]),0)
        added=np.minimum(deficit,headroom)*mask*detail*amount
        candidate=added[...,None]*(ref_tinted/ref_luma)
        previous=extra[c:d,a:b]
        np.copyto(previous,candidate,where=(added>_luma(previous))[...,None])
    return extra
