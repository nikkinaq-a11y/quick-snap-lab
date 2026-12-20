"""Reference-sampled additive shadow illumination in linear RGB.

A nearby patch of the same surface is a proxy for unshadowed illumination.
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
    same material. Reference luminance estimates an illumination deficit
    on a smoothed base layer; modulate the added light by the original
    local reflectance proxy instead of painting reference RGB over it.
    Fine relative luminance and color variation survive. Overlaps do not stack.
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
        # Reference sets light level and a limited color adaptation, never
        # a replacement skin color.
        sample=lit[c:d,a:b][patch]
        target=float(np.median(_luma(sample)))
        ref_rgb=np.median(sample,axis=0)
        if target<=1e-5:
            continue
        # Pad the crop for a spatially smooth estimate of the local baseline.
        sigma=max(.9,min(rx,ry)*.32)
        pad=4*sigma
        a,b=max(0,int(cx-1.15*rx-pad)),min(w,int(cx+1.15*rx+pad)+1)
        c,d=max(0,int(cy-1.15*ry-pad)),min(h,int(cy+1.15*ry+pad)+1)
        yy,xx=np.ogrid[c:d,a:b]
        dist=np.sqrt(((xx+.5-cx)/rx)**2+((yy+.5-cy)/ry)**2)
        mask=(1-_smoothstep(.50,1.15,dist))*np.clip(weight,0,1)
        y=_luma(original[c:d,a:b])
        base_rgb=gaussian_filter(lit[c:d,a:b],sigma=(sigma,sigma,0),mode="reflect")
        baseline=_luma(base_rgb)
        source_base=gaussian_filter(y,sigma,mode="reflect")
        # Protect eyelashes, pupils, nostrils and other dark high-frequency
        # structures based on local contrast, not absolute skin brightness.
        detail=_smoothstep(.20,.65,y/np.maximum(source_base,1e-6))
        if depth_incident is None:
            incident=(1.5/np.clip(meters,1,8))**2
        else:
            incident=depth_incident[c:d,a:b]
        amount=np.clip(strength,0,1)*(1-np.exp(-1.5*flash_gain*incident))
        # Factor the patch into a low-frequency lighting base and local
        # reflectance variation. Adding light to that base, then multiplying
        # by the original detail ratio, retains pores, freckles, fine tonal
        # variation and local RGB color detail.
        # No per-pixel reference ceiling: that flattened brighter texture.
        local=lit[c:d,a:b]
        deficit=np.maximum(.94*target-baseline,0)
        gain=np.minimum(deficit/np.maximum(baseline,1e-5),2.5)
        gain=gaussian_filter(gain,sigma=max(.5,sigma*.40),mode="reflect")
        gain*=mask*detail*amount
        # Added light still depends on the material at EACH pixel. Flash
        # temperature can tint the contribution; default tint is neutral.
        base_chroma=base_rgb/np.maximum(baseline[...,None],1e-6)
        ref_chroma=ref_rgb/max(float(_luma(ref_rgb)),1e-6)
        # A shadow may inherit the ambient light's color cast. Estimate a
        # restrained chromatic adaptation of the *added light* only. This
        # scales local RGB detail; never substitutes the reference color.
        adaptation=np.clip(ref_chroma/np.maximum(base_chroma,1e-6),.75,1.33)**.6
        reflected=local*adaptation*tint
        reflected*=(_luma(local)/np.maximum(_luma(reflected),1e-8))[...,None]
        candidate=reflected*gain[...,None]
        added=_luma(candidate)
        previous=extra[c:d,a:b]
        np.copyto(previous,candidate,where=(added>_luma(previous))[...,None])
    return extra
