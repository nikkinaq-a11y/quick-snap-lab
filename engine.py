"""QuickSnap Lab experimental deterministic photographic processing.

Inputs/outputs are sRGB uint8 RGB. Light adjustments operate in linear RGB.
This is an empirical starting point, not a measured film stock or true 3D relight.
"""
from __future__ import annotations
from dataclasses import dataclass, fields
import numpy as np
from scipy.ndimage import gaussian_filter

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)

@dataclass(frozen=True)
class Settings:
    film: float = .75
    warmth: float = -.32
    contrast: float = .30
    saturation: float = .06
    softness: float = .20
    grain: float = .22
    flash: float = .72
    fill: float = .70
    ambient: float = .52
    flash_warmth: float = -.28
    seed: int = 42

    @classmethod
    def from_dict(cls, values: dict | None):
        values = values or {}
        ranges = {"warmth": (-1, 1), "saturation": (-1, 1), "flash_warmth": (-1, 1),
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
            cleaned[f.name] = int(np.clip(v, lo, hi)) if f.name == "seed" else float(np.clip(v, lo, hi))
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

def subject_mask(shape, regions):
    """Feathered ellipses in normalized image coordinates; union, not sum."""
    h,w = shape[:2]
    yy,xx = np.ogrid[0:h,0:w]
    xx=(xx.astype(np.float32)+.5)/w
    yy=(yy.astype(np.float32)+.5)/h
    mask=np.zeros((h,w),dtype=np.float32)
    for r in list(regions or [])[:24]:
        try:
            cx,cy,rx,ry=(float(r[k]) for k in ("x","y","rx","ry"))
            if not all(np.isfinite(v) for v in (cx,cy,rx,ry)): continue
            cx,cy=np.clip(cx,0,1),np.clip(cy,0,1)
            rx,ry=np.clip(rx,.015,1.5),np.clip(ry,.015,1.5)
            weight=float(np.clip(float(r.get("weight",1)),0,1))
            if not np.isfinite(weight): continue
        except (KeyError, ValueError, TypeError):
            continue
        distance=np.sqrt(((xx-cx)/rx)**2+((yy-cy)/ry)**2)
        ellipse=(1-smoothstep(.55,1.15,distance))*weight
        np.maximum(mask,ellipse,out=mask)
    return mask

def flash_pass(rgb, s, regions):
    mask=subject_mask(rgb.shape,regions)
    if s.flash == 0 or not np.any(mask):
        return rgb.copy(), mask
    x=srgb_to_linear(rgb)
    y=luma(x)
    # Local contrast estimates are used to favor shadow fill, not to equalize skin.
    local=gaussian_filter(y,sigma=max(1,min(y.shape)*.022),mode="reflect")
    recess=np.clip((local-y)/(local+.035),0,1)
    # An effective reflectance proxy. It cannot recover material albedo from one RGB photo.
    shadow=np.clip(1-np.sqrt(np.maximum(y,0)),0,1)
    delta_stops = s.flash*mask*(.52+s.fill*(.7*shadow+1.1*recess))
    ambient_gain=np.exp2(-s.ambient*s.flash*(1-mask))
    flash_gain=np.exp2(delta_stops)-1
    # Small neutral/cool fill rather than a skin-specific recolor.
    tint=np.array([1+.26*s.flash_warmth,1,1-.36*s.flash_warmth],dtype=np.float32)
    lit=x*ambient_gain[...,None]+x*flash_gain[...,None]*tint
    # Compress newly created highlights, keeping the source highlights intact where possible.
    peak=lit.max(axis=-1)
    old_peak=x.max(axis=-1)
    shoulder=np.clip((peak-.78)/.22,0,1)
    compressed=.78+.22*(1-np.exp(-np.maximum(peak-.78,0)/.22))
    target=np.where(peak>.78,np.maximum(np.minimum(old_peak,peak),compressed),peak)
    blend=shoulder*mask
    lit*=((1-blend)+blend*target/np.maximum(peak,1e-6))[...,None]
    return to_u8(linear_to_srgb(lit)), mask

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
    x=np.clip(x,0,1)
    encoded=linear_to_srgb(x)
    if s.softness:
        # Suppress microcontrast rather than replacing the photo with soft focus.
        sig=max(.45,min(rgb.shape[:2])/1200*.8)
        blurred=gaussian_filter(encoded,sigma=(sig,sig,0),mode="reflect")
        encoded=encoded*(1-.34*s.softness)+blurred*(.34*s.softness)
    if s.grain:
        rng=np.random.default_rng(s.seed)
        h,w=rgb.shape[:2]
        # Correlated, seeded, brightness-dependent noise; exploratory grain model.
        sigma=max(.45,min(h,w)/2200*.9)
        noise=gaussian_filter(rng.standard_normal((h,w),dtype=np.float32),sigma=sigma,mode="reflect")
        noise/=max(float(noise.std()),1e-6)
        yl=luma(encoded)
        weight=.28+.72*np.sqrt(np.clip(4*yl*(1-yl),0,1))
        encoded+=noise[...,None]*(s.grain*.024*weight)[...,None]
        if s.grain>.01:
            for c in range(3):
                chroma=gaussian_filter(rng.standard_normal((h,w),dtype=np.float32),sigma=sigma,mode="reflect")
                encoded[...,c]+=chroma*s.grain*.004*weight
    original=np.asarray(rgb,dtype=np.float32)/255
    return to_u8(original*(1-s.film)+np.clip(encoded,0,1)*s.film)

def render(rgb, settings=None, regions=None, variant="both"):
    s=settings if isinstance(settings,Settings) else Settings.from_dict(settings)
    if variant=="original": return rgb.copy()
    if variant=="film":return film_pass(rgb,s)
    if variant=="mask":return to_u8(subject_mask(rgb.shape,regions))
    flashed,_=flash_pass(rgb,s,regions)
    if variant=="flash":return flashed
    if variant=="both":return film_pass(flashed,s)
    raise ValueError("Unknown render variant")

def render_all(rgb,settings=None,regions=None):
    s=settings if isinstance(settings,Settings) else Settings.from_dict(settings)
    flashed,mask=flash_pass(rgb,s,regions)
    return {"original":rgb,"film":film_pass(rgb,s),"flash":flashed,
            "both":film_pass(flashed,s),"mask":to_u8(mask)}
