"""Local-only photographic workbench. Run python app.py."""
from __future__ import annotations
import argparse, base64, io, json, math, secrets, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from PIL import Image, ImageOps, ImageCms, UnidentifiedImageError
import numpy as np
from engine import Settings, render_all, render
from geometry import resize_float, relative_to_z, normal_visualization
import depth_estimator

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC=True
except ImportError:
    HEIC=False

ROOT=Path(__file__).resolve().parent
MAX_UPLOAD=35*1024*1024
MAX_PIXELS=12_000_000
MAX_DECODE=55_000_000
PREVIEW=1250
Image.MAX_IMAGE_PIXELS=MAX_DECODE
IMAGES={}
DEPTHS={}
ESTIMATE_LOCK=threading.Lock()
LOCK=threading.Lock()
RENDER_LOCK=threading.Lock()
SRGB=ImageCms.createProfile("sRGB")
SRGB_BYTES=ImageCms.ImageCmsProfile(SRGB).tobytes()

def decode_photo(data):
    with Image.open(io.BytesIO(data)) as source:
        if source.width*source.height>MAX_DECODE:raise ValueError("Photo is too large (maximum 55 MP).")
        im=ImageOps.exif_transpose(source)
        if im.info.get("icc_profile"):
            try:
                im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"])),SRGB,outputMode="RGB")
            except (OSError, ValueError, ImageCms.PyCMSError):
                im=im.convert("RGB")
        else:im=im.convert("RGB")
        original_size=im.size
        if im.width*im.height>MAX_PIXELS:
            scale=math.sqrt(MAX_PIXELS/(im.width*im.height))
            im.thumbnail((max(1,int(im.width*scale)),max(1,int(im.height*scale))),Image.Resampling.LANCZOS)
        return im.copy(),original_size

def decode_relative_depth(data,photo_size):
    """Import an aligned grayscale 8/16-bit relative map; never guess channel order."""
    with Image.open(io.BytesIO(data)) as source:
        if source.width*source.height>MAX_DECODE:raise ValueError("Depth map is too large.")
        im=ImageOps.exif_transpose(source)
        if abs(math.log((im.width/im.height)/(photo_size[0]/photo_size[1])))>.025:
            raise ValueError("Depth map aspect ratio must match the oriented photograph.")
        if im.mode=="L":
            d=np.asarray(im,dtype=np.float32)/255
        elif im.mode in ("I;16","I;16L","I;16B","I"):
            raw=np.asarray(im,dtype=np.float32)
            if not np.isfinite(raw).all() or raw.min()<0 or raw.max()>65535:
                raise ValueError("Use an unsigned 8- or 16-bit grayscale depth PNG.")
            d=raw/65535
        elif im.mode in ("RGB","RGBA"):
            rgb=np.asarray(im.convert("RGB"))
            if np.max(np.abs(rgb[...,0].astype(np.int16)-rgb[...,1]))>1 or np.max(np.abs(rgb[...,0].astype(np.int16)-rgb[...,2]))>1:
                raise ValueError("Use a grayscale depth map, not a colorized visualization.")
            d=rgb[...,0].astype(np.float32)/255
        else:
            raise ValueError("Use an 8- or 16-bit grayscale depth PNG or TIFF.")
    scale=min(1,1250/max(d.shape))
    return resize_float(d,(max(1,round(d.shape[0]*scale)),max(1,round(d.shape[1]*scale))))

def store_depth(token,depth,provenance):
    with LOCK:
        if token not in IMAGES:raise ValueError("Photo session expired. Please re-import the image.")
        DEPTHS[token]=(depth,provenance)
    return {"source":provenance,"preview":data_url(np.rint(np.clip(depth,0,1)*255).astype(np.uint8),"PNG"),"size":[depth.shape[1],depth.shape[0]]}

def encode(arr,fmt="JPEG",quality=93):
    b=io.BytesIO()
    pic=Image.fromarray(arr) if isinstance(arr,np.ndarray) else arr
    options={"quality":quality,"subsampling":0,"icc_profile":SRGB_BYTES} if fmt=="JPEG" else {}
    if fmt=="PNG" and pic.mode=="RGB":options["icc_profile"]=SRGB_BYTES
    pic.save(b,format=fmt,**options)
    return b.getvalue()

def data_url(arr,fmt="JPEG"):
    return "data:image/"+("jpeg" if fmt=="JPEG" else "png")+";base64,"+base64.b64encode(encode(arr,fmt)).decode()

class Handler(BaseHTTPRequestHandler):
    def send(self,body,content_type,status=200,extra=None):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        if extra:
            for k,v in extra.items():self.send_header(k,v)
        self.end_headers()
        self.wfile.write(body)

    def json(self,obj,status=200):
        self.send(json.dumps(obj).encode(),"application/json",status)

    def do_GET(self):
        if self.path in ("/","/index.html"):
            self.send((ROOT/"web"/"index.html").read_bytes(),"text/html; charset=utf-8")
        elif self.path=="/api/capabilities":
            self.json({"heic":HEIC,"max_export_pixels":MAX_PIXELS,"depth_estimator":depth_estimator.available()})
        else:self.json({"error":"Not found"},404)

    def do_POST(self):
        try:
            size=int(self.headers.get("Content-Length","0"))
            if size<=0 or size>MAX_UPLOAD:raise ValueError("Upload must be between 1 byte and 35 MB.")
            body=self.rfile.read(size)
            parsed=urlsplit(self.path)
            route=parsed.path
            if route=="/api/load":
                im,orig=decode_photo(body)
                preview=im.copy()
                preview.thumbnail((PREVIEW,PREVIEW),Image.Resampling.LANCZOS)
                arr=np.array(preview)
                token=secrets.token_urlsafe(24)
                with LOCK:
                    IMAGES[token]=(im,arr)
                    while len(IMAGES)>2:
                        old=next(iter(IMAGES));IMAGES.pop(old);DEPTHS.pop(old,None)
                self.json({"token":token,"original":data_url(arr),"width":im.width,"height":im.height,
                           "original_size":orig,"preview_size":preview.size})
            elif route=="/api/depth/import":
                token=parse_qs(parsed.query).get("token",[""])[0]
                with LOCK:entry=IMAGES.get(token)
                if entry is None:raise ValueError("Photo session expired. Please re-import the image.")
                depth=decode_relative_depth(body,entry[0].size)
                self.json(store_depth(token,depth,"Imported relative depth"))
            elif route=="/api/depth/estimate":
                token=json.loads(body).get("token")
                with LOCK:entry=IMAGES.get(token)
                if entry is None:raise ValueError("Photo session expired. Please re-import the image.")
                if not depth_estimator.available():raise ValueError("Install optional dependencies: pip install -r requirements-depth.txt")
                try:
                    with ESTIMATE_LOCK:
                        depth=depth_estimator.estimate_relative_depth(entry[0])
                except Exception as exc:
                    self.log_message("Local depth estimation failed: %s",exc)
                    raise ValueError("Local depth estimation failed. Check Terminal for details, including model download or dependency issues.") from exc
                self.json(store_depth(token,depth,"Depth Anything V2 Small (estimated relative depth)"))
            elif route=="/api/depth/clear":
                token=json.loads(body).get("token")
                with LOCK:DEPTHS.pop(token,None)
                self.json({"ok":True})
            elif route in ("/api/process","/api/export"):
                req=json.loads(body)
                with LOCK:
                    entry=IMAGES.get(req.get("token"))
                    depth_entry=DEPTHS.get(req.get("token"))
                if entry is None:raise ValueError("Photo session expired. Please re-import the image.")
                im,arr=entry
                depth=depth_entry[0] if depth_entry else None
                settings=Settings.from_dict(req.get("settings"))
                regions=req.get("regions",[])
                if not isinstance(regions,list):raise ValueError("Invalid regions.")
                if route=="/api/process":
                    with RENDER_LOCK:
                        results=render_all(arr,settings,regions,depth)
                        response={k:data_url(v,"PNG" if k in ("mask","shadow_map") else "JPEG") for k,v in results.items()}
                        if depth is not None:
                            visual=resize_float(depth,arr.shape[:2])
                            z=relative_to_z(visual,settings.depth_near,settings.depth_far,settings.depth_mode)
                            response["normals"]=data_url(normal_visualization(z,settings.diagonal_fov),"PNG")
                            response["depth_active"]=settings.depth_enabled>=.5
                    self.json(response)
                else:
                    mode=req.get("variant","both")
                    fmt="PNG" if req.get("format")=="png" else "JPEG"
                    with RENDER_LOCK:
                        result=render(np.asarray(im),settings,regions,mode,depth)
                        out=encode(result,fmt,quality=96)
                    self.send(out,"image/png" if fmt=="PNG" else "image/jpeg",
                              extra={"Content-Disposition":f'attachment; filename="quicksnap-{mode}.{"png" if fmt=="PNG" else "jpg"}"'})
            elif route=="/api/clear":
                token=json.loads(body).get("token")
                with LOCK:
                    IMAGES.pop(token,None);DEPTHS.pop(token,None)
                self.json({"ok":True})
            else:self.json({"error":"Not found"},404)
        except (ValueError,TypeError,KeyError,AttributeError,json.JSONDecodeError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
            self.json({"error":str(exc) if not isinstance(exc,UnidentifiedImageError) else "Unsupported image. Try JPEG, PNG, or WebP; HEIC needs pillow-heif."},400)
        except Exception as exc:
            self.log_message("Error: %s",exc)
            self.json({"error":"Processing failed. Check terminal logs."},500)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    url=f"http://127.0.0.1:{args.port}"
    print("QuickSnap Lab • "+url+" • photos stay on this machine",flush=True)
    if not args.no_browser:threading.Timer(.35,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()

if __name__=="__main__":main()
