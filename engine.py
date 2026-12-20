"""QuickSnap Lab experimental deterministic photographic processing.

Inputs/outputs are sRGB uint8 RGB. Light adjustments operate in linear RGB.
v0.5: detail-preserving shadow illumination, grain and depth-guided flash.
Not a measured film stock or true 3D relight.
"""
from __future__ import annotations
from dataclasses import dataclass, fields, replace
import colorsys
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw
from geometry import relative_flash_field
from relighting import additive_shadow_light

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)

@dataclass(frozen=True)
class Settings:
    film: float = 1.0
    warmth: float = 0.0
    tint: float = 0.0
    shadow_hue: float = .57
    shadow_tint: float = 0.0
    highlight_hue: float = .10
    highlight_tint: float = 0.0
    contrast: float = 0.0
    saturation: float = 0.0
    softness: float = 0.0
    grain: float = .38
    grain_size: float = .45
    grain_color: float = .18
    flash: float = .82
    fill: float = .82
    shadow_light: float = .35
    ambient: float = .62
    flash_warmth: float = 0.0
    depth_enabled: float = 1.0
    depth_near: float = 1.5
    depth_far: float = 5.0
    depth_mode: int = 0
    normal_strength: float = .6
    diagonal_fov: float = 84
    seed: int = 42

    @classmethod
    def from_dict(cls, values: dict | None):
        values = values or {}
        ranges = {"warmth": (-1, 1), "saturation": (-1, 1), "flash_warmth": (-1, 1),
                  "tint": (-1,1), "depth_near": (.7,8), "depth_far": (1,20), "diagonal_fov": (40,110), "depth_mode": (0,1),
                  "seed": (0, 2**32-1)}
        cleaned = {}
        for f in fields(cls):
            default = getattr(cls(), f.name)
            try:
                v = float(values.get(f.name, default))
                if not np.isfinite(v):
                    v = default
            except (ValueError, TypeError):
                v = default
            lo, hi = ranges.get(f.name, (0, 1))
            cleaned[f.name] = int(np.clip(v, lo, hi)) if f.name in ("seed","depth_mode") else float(np.clip(v, lo, hi))
        return cls(**cleaned)

def srgb_to_linear(rgb):
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).astype(np.float32)

def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1/2.4) - .055).astype(np.float32)

def to_u8(x):
    return np.rint(np.clip(x,0,1) * 255).astype(np.uint8)

def luma(rgb):
    return rgb[...,0]*LUMA[0]+rgb[...,1]*LUMA[1]+rgb[...,2]*LUMA[2]

def smoothstep(edge0, edge1, x):
    t = np.clip((x-edge0)/(edge1-edge0), 0, 1)
    return t*t*(3-2*t)

def flash_fields(shape, regions):
    """Coverage, inverse-square illumination and facial fill fields.

    Distances are user-entered estimates in meters; the ellipse is a selection,
    NOT a depth map, geometry estimate or a detected face. Merge by maximum.
    """
    h,w = shape[:2]
    yy,xx = np.ogrid[0:h,0:w]
    xx=(xx.astype(np.float32)+.5)/w
    yy=(yy.astype(np.float32)+.5)/h
    coverage=np.zeros((h,w),dtype=np.float32)
    incident=np.zeros_like(coverage)
    face=np.zeros_like(coverage)
    for r in list(regions or [])[:24]:
        if not isinstance(r,dict) or r.get("kind")=="shadow": continue
        try:
            weight=float(r.get("weight",1))
            meters=float(r.get("meters",1.5))
            if not all(np.isfinite(v) for v in (weight,meters)): continue
            weight=float(np.clip(weight,0,1))
            meters=float(np.clip(meters,1,8))
            if "points" in r:
                # A user-traced silhouette can follow the subject more accurately
                # than ellipses and avoid relighting nearby walls in the selection.
                points=r["points"]
                if not isinstance(points,list) or not 3<=len(points)<=256: continue
                pts=[(float(p["x"]),float(p["y"])) for p in points]
                if not all(np.isfinite(v) for p in pts for v in p): continue
                matte=Image.new("L",(w,h),0)
                ImageDraw.Draw(matte).polygon([(round(np.clip(x,0,1)*(w-1)),round(np.clip(y,0,1)*(h-1))) for x,y in pts],fill=255)
                ellipse=gaussian_filter(np.asarray(matte,dtype=np.float32)/255,
                                        sigma=max(.65,min(h,w)*.006),mode="nearest")*weight
            else:
                cx,cy,rx,ry=(float(r[k]) for k in ("x","y","rx","ry"))
                if not all(np.isfinite(v) for v in (cx,cy,rx,ry)): continue
                cx,cy=np.clip(cx,0,1),np.clip(cy,0,1)
                rx,ry=np.clip(rx,.015,1.5),np.clip(ry,.015,1.5)
                rnorm=np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
                # Mostly flat center with a softened transition.
                ellipse=(1-smoothstep(.72,1.13,rnorm))*weight
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        beam=ellipse*(1.5/meters)**2
        np.maximum(coverage,ellipse,out=coverage)
        np.maximum(incident,beam,out=incident)
        if r.get("kind")=="face":
            np.maximum(face,beam,out=face)
    return coverage,incident,face

def subject_mask(shape, regions):
    return flash_fields(shape,regions)[0]

def flash_pass(rgb, s, regions, depth=None, diagnostic=False):
    depth_active=depth is not None and s.depth_enabled>=.5
    if depth_active:
        incident=relative_flash_field(depth,rgb.shape,s.depth_near,s.depth_far,s.depth_mode,s.diagonal_fov,s.normal_strength)
        # In depth mode the full frame receives light by distance/orientation.
        # Face regions only increase local shadow fill (the map sets distance).
        face_regions=[dict(r,meters=1.5) for r in (regions or []) if isinstance(r,dict) and r.get("kind")=="face"]
        face_coverage=subject_mask(rgb.shape,face_regions)
        face=face_coverage*incident
        coverage=np.clip(incident,0,1)
    else:
        coverage,incident,face=flash_fields(rgb.shape,regions)
    broad=bool(np.any(incident))
    has_shadow=any(isinstance(r,dict) and r.get("kind")=="shadow" for r in (regions or []))
    if s.flash == 0 or (not broad and not (has_shadow and s.shadow_light)):
        result=(rgb.copy(),coverage)
        return (*result,np.zeros(rgb.shape[:2],dtype=np.uint8)) if diagnostic else result
    x=srgb_to_linear(rgb)
    y=luma(x)
    # Ambient exposure is reduced globally, as in a fixed-exposure camera.
    # Then a separate frontal illumination term is added by region and distance.
    ambient_gain=np.exp2(-2.1*s.ambient*s.flash) if broad else 1.0
    flash_gain=np.exp2(1.45*s.flash)-1
    # A local, band-limited proxy for directional shadows. The face selection
    # specifically increases fill; local texture (notably eyes/lips/hair) remains.
    # This cannot recover actual albedo, occlusion or existing light directions.
    short=min(y.shape)
    base=gaussian_filter(y,sigma=max(.8,short*.006),mode="reflect")
    surround=gaussian_filter(base,sigma=max(1,short*.030),mode="reflect")
    deficit=np.clip(np.log2((surround+.018)/(base+.018)),0,1.65)
    deficit=gaussian_filter(deficit,sigma=max(.7,short*.0025),mode="reflect")
    # Avoid treating very dark reflectance as a removable lighting shadow.
    deficit*=smoothstep(.012,.085,base)
    local_strength=np.maximum(.28*incident,face)
    fill_factor=np.exp2(s.fill*1.35*deficit)-1
    effective=incident+local_strength*fill_factor
    tint=np.array([2**(.35*s.flash_warmth),1,2**(-.45*s.flash_warmth)],dtype=np.float32)
    lit=x*ambient_gain+x*(flash_gain*effective)[...,None]*tint
    # Preserve highlight color ratios and compress new overexposure smoothly.
    peak=lit.max(axis=-1)
    original_peak=x.max(axis=-1)
    knee=.76
    rolled=knee+(1-knee)*(1-np.exp(-np.maximum(peak-knee,0)/(1-knee)))
    target=np.where(peak>knee,np.maximum(np.minimum(original_peak,peak),rolled),peak)
    lit*= (target/np.maximum(peak,1e-8))[...,None]
    # Estimate localized light after the broad flash shoulder. This avoids
    # driving already-relit skin back through the steep highlight compression.
    # Apply a separate gentle shoulder only where additional light would
    # approach clipping, keeping the correction transparent elsewhere.
    if has_shadow and s.shadow_light:
        extra=additive_shadow_light(x,lit,regions,s.shadow_light,flash_gain,tint,incident if depth_active else None)
        local_lit=lit+extra
        old_peak=lit.max(axis=-1)
        new_peak=local_lit.max(axis=-1)
        local_knee=np.maximum(.88,old_peak)
        headroom=np.maximum(1-local_knee,1e-6)
        over=np.maximum(new_peak-local_knee,0)
        compressed=local_knee-headroom*np.expm1(-over/headroom)
        local_peak=np.where(new_peak>local_knee,compressed,new_peak)
        local_lit*= (local_peak/np.maximum(new_peak,1e-8))[...,None]
        applied=np.maximum(luma(local_lit)-luma(lit),0)
        light_map=to_u8(np.clip(applied/.35,0,1)) if diagnostic else None
        lit=local_lit
    else:
        light_map=np.zeros(rgb.shape[:2],dtype=np.uint8) if diagnostic else None
    result=(to_u8(linear_to_srgb(lit)),coverage)
    return (*result,light_map) if diagnostic else result

def _grain_field(rng, shape, sigma):
    """Two spatial scales approximate dye-cloud texture and small clusters."""
    field=gaussian_filter(rng.standard_normal(shape,dtype=np.float32),sigma,mode="reflect")
    field/=max(float(field.std()),1e-6)
    cluster=gaussian_filter(rng.standard_normal(shape,dtype=np.float32),sigma*2.15,mode="reflect")
    cluster/=max(float(cluster.std()),1e-6)
    field=field*.84+cluster*.54
    field-=field.mean()
    field/=max(float(field.std()),1e-6)
    return field

def grain_linear(x, s):
    """Approximate positive-scan density fluctuations, not a measured emulsion.

    Apply correlated stochastic fluctuations in log-transmittance (exposure
    stops), with exposure-dependent amplitude and weak separate color layers.
    Grain radii scale with frame dimensions rather than staying one pixel wide.
    """
    if not s.grain: return x.copy()
    rng=np.random.default_rng(s.seed)
    shape=x.shape[:2]
    sigma=max(.25,(.38+1.75*s.grain_size)*max(shape)/2000)
    y=luma(x)
    # Less grain in near-white highlights; exact black stays black.
    weight=.32+.68*(1-smoothstep(.27,.94,y))
    spread=.34*s.grain*weight
    shared=_grain_field(rng,shape,sigma)
    shared*=spread
    # Center the multiplicative distribution in linear light to limit bias.
    shared-=.5*np.log(2)*spread**2
    out=np.empty_like(x)
    for c in range(3):
        if s.grain_color:
            layer_spread=spread*.55*s.grain_color
            z=_grain_field(rng,shape,sigma*(.94+.10*c))*layer_spread
            z-=.5*np.log(2)*layer_spread**2
            out[...,c]=x[...,c]*np.exp2(shared+z)
        else:
            out[...,c]=x[...,c]*np.exp2(shared)
    return np.clip(out,0,1)

def grain_pass(rgb,s):
    if not s.film or not s.grain: return rgb.copy()
    x=srgb_to_linear(rgb)
    noisy=linear_to_srgb(grain_linear(x,s))
    return to_u8((1-s.film)*(np.asarray(rgb,dtype=np.float32)/255)+s.film*noisy)

def _hue_vector(hue):
    # Signed channel direction in exposure stops, centered around zero.
    rgb=np.array(colorsys.hsv_to_rgb(float(hue)%1,1,1),dtype=np.float32)
    return rgb-rgb.mean()

def apply_tints(x,s):
    """Luminance-preserving global magenta/green and split-tone adjustments.

    Color stays neutral when the amounts are zero. Shadow/highlight hue selects
    a direction, not an independent exposure. Compress chroma toward gray only
    when needed to stay in gamut, preserving luminance and avoiding clipping.
    """
    if not (s.tint or s.shadow_tint or s.highlight_tint):
        return x
    y=luma(x)
    shadows=1-smoothstep(.06,.39,y)
    highlights=smoothstep(.27,.76,y)
    stops=np.zeros_like(x)
    stops+=np.array([.22,-.32,.22],dtype=np.float32)*s.tint
    stops+=shadows[...,None]*s.shadow_tint*.75*_hue_vector(s.shadow_hue)
    stops+=highlights[...,None]*s.highlight_tint*.75*_hue_vector(s.highlight_hue)
    adjusted=x*np.exp2(stops)
    adjusted*= (y/np.maximum(luma(adjusted),1e-8))[...,None]
    chroma=adjusted-y[...,None]
    positive=np.max(chroma,axis=-1)
    negative=np.max(-chroma,axis=-1)
    cap=np.minimum(1,np.minimum((1-y)/np.maximum(positive,1e-8),y/np.maximum(negative,1e-8)))
    return np.clip(y[...,None]+chroma*cap[...,None],0,1)

def film_pass(rgb, s):
    if s.film==0:
        return rgb.copy()
    x=srgb_to_linear(rgb)
    # Mild neutral/cool balance and contrast curve. Avoid blanket sepia and faded blacks.
    x *= np.array([2**(.50*s.warmth),1,2**(-.60*s.warmth)],dtype=np.float32)
    y=luma(x)
    perceptual=np.sqrt(np.clip(y,0,1))
    target=perceptual+s.contrast*.20*(perceptual-.47)*4*perceptual*(1-perceptual)
    target=np.clip(target,0,1)**2
    x *= (target/np.maximum(y,1e-6))[...,None]
    y=luma(x)
    # Hue-neutral saturation and controlled highlight compression.
    x=y[...,None]+(x-y[...,None])*(1+.24*s.saturation)
    x=apply_tints(np.clip(x,0,1),s)
    encoded=linear_to_srgb(x)
    if s.softness:
        # Suppress microcontrast rather than replacing the photo with soft focus.
        sig=max(.45,min(rgb.shape[:2])/1200*.8)
        blurred=gaussian_filter(encoded,sigma=(sig,sig,0),mode="reflect")
        encoded=encoded*(1-.34*s.softness)+blurred*(.34*s.softness)
    if s.grain:
        # Decode the optical/color result back into linear light before grain.
        linear=np.where(encoded<=.04045,encoded/12.92,((encoded+.055)/1.055)**2.4).astype(np.float32)
        encoded=linear_to_srgb(grain_linear(linear,s))
    original=np.asarray(rgb,dtype=np.float32)/255
    return to_u8(original*(1-s.film)+np.clip(encoded,0,1)*s.film)

def render(rgb, settings=None, regions=None, variant="both", depth=None):
    s=settings if isinstance(settings,Settings) else Settings.from_dict(settings)
    if variant=="original": return rgb.copy()
    if variant=="film":return film_pass(rgb,s)
    if variant=="grain":return grain_pass(rgb,s)
    if variant=="color":return film_pass(rgb,replace(s,grain=0,softness=0))
    if variant=="shadow_map":return flash_pass(rgb,s,regions,depth,diagnostic=True)[2]
    flashed,mask=flash_pass(rgb,s,regions,depth)
    if variant=="mask":return to_u8(mask)
    if variant=="flash":return flashed
    if variant=="both":return film_pass(flashed,s)
    raise ValueError("Unknown render variant")

def render_all(rgb,settings=None,regions=None,depth=None):
    s=settings if isinstance(settings,Settings) else Settings.from_dict(settings)
    flashed,mask,shadow_map=flash_pass(rgb,s,regions,depth,diagnostic=True)
    return {"original":rgb,"film":film_pass(rgb,s),"flash":flashed,
            "both":film_pass(flashed,s),"mask":to_u8(mask),"shadow_map":shadow_map}
