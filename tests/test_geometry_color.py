import io
import unittest
from dataclasses import replace
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from geometry import relative_to_z, geometry_from_z, relative_flash_field, normal_visualization
from engine import Settings, apply_tints, luma, render, flash_pass
from app import decode_relative_depth
from depth_estimator import normalize_prediction

class GeometryTests(unittest.TestCase):
    def test_inverse_depth_anchors(self):
        d=np.array([[0,.5,1]],np.float32)
        z=relative_to_z(d,1.5,6)
        self.assertAlmostEqual(float(z[0,0]),6,places=5)
        self.assertAlmostEqual(float(z[0,2]),1.5,places=5)
        self.assertAlmostEqual(float(z[0,1]),2.4,places=5)
        self.assertTrue(np.allclose(relative_to_z(d,1.5,6,1),[[1.5,3.75,6]]))
    def test_front_plane_falloff(self):
        z=np.full((101,101),1.5,np.float32)
        near,n,c=geometry_from_z(z,84,1)
        far,_,_=geometry_from_z(z*2,84,1)
        self.assertTrue(np.allclose(n[50,50],[0,0,-1],atol=1e-4))
        self.assertGreater(c[50,50],.99)
        self.assertAlmostEqual(float(near[50,50]/far[50,50]),4,delta=.01)
    def test_orientation_and_boundaries(self):
        h=w=151;f=.5*np.hypot(w,h)/np.tan(np.deg2rad(42))
        u=(np.arange(w)+.5-w/2)/f
        z=np.broadcast_to(1.5/(1+.8*u),(h,w)).astype(np.float32)
        flat,_,_=geometry_from_z(z,84,0)
        angled,normal,conf=geometry_from_z(z,84,1)
        self.assertLess(float(angled[75,75]),float(flat[75,75])*.90)
        self.assertGreater(conf[75,75],.9)
        step=np.ones((h,w),np.float32)*1.5;step[:,w//2:]=5
        _,_,trust=geometry_from_z(step)
        self.assertLess(trust[75,w//2],.05)
        self.assertEqual(normal_visualization(step).shape,(h,w,3))
        # A softened depth edge should transition toward the nearer surface,
        # without an artificial dark contour from invalid edge normals.
        matte=np.zeros((1024,768),np.float32);matte[:,250:600]=1
        matte=gaussian_filter(matte,4.6)
        field,_,_=geometry_from_z(5*(1-matte)+1.5*matte)
        self.assertGreater(float(np.min(np.diff(field[512,230:272]))),-.002)
    def test_depth_mode_runs_without_manual_regions(self):
        rgb=np.full((120,160,3),110,np.uint8)
        depth=np.zeros((120,160),np.float32);depth[:,:80]=1
        out,field=flash_pass(rgb,Settings(),[],depth)
        self.assertGreater(out[60,40].mean(),out[60,120].mean()+25)
        self.assertGreater(field[60,40],field[60,120])
        self.assertTrue(np.array_equal(render(rgb,Settings(depth_enabled=0),[],"flash",depth),rgb))
        self.assertTrue(np.array_equal(render(rgb,Settings(flash=0),[],"flash",depth),rgb))
        self.assertEqual(relative_flash_field(depth,(220,280)).shape,(220,280))
    def test_rgba_colormap_rejected_and_depth_16bit(self):
        vals=np.tile(np.linspace(0,65535,20).astype(np.uint16),(10,1))
        b=io.BytesIO();Image.fromarray(vals).save(b,format="PNG")
        d=decode_relative_depth(b.getvalue(),(200,100))
        self.assertAlmostEqual(float(d[0,0]),0)
        self.assertAlmostEqual(float(d[0,-1]),1)
        with self.assertRaises(ValueError):decode_relative_depth(b.getvalue(),(100,100))
        b=io.BytesIO();Image.new("RGB",(20,10),(255,0,0)).save(b,format="PNG")
        with self.assertRaises(ValueError):decode_relative_depth(b.getvalue(),(200,100))
    def test_normalize_prediction(self):
        data=np.arange(100,dtype=np.float32).reshape(10,10)
        n=normalize_prediction(data)
        self.assertEqual(n.min(),0);self.assertEqual(n.max(),1)
        self.assertTrue(np.allclose(normalize_prediction(np.ones((5,5))),.5))
        with self.assertRaises(ValueError):normalize_prediction(np.array([[np.nan]]))

class ColorTests(unittest.TestCase):
    def test_zero_tints_identity(self):
        x=np.tile(np.linspace(.02,.95,100,dtype=np.float32),(3,1)).T.reshape(1,100,3)
        self.assertTrue(np.array_equal(apply_tints(x,Settings()),x))
    def test_split_tint_luminance_and_selectivity(self):
        x=np.broadcast_to(np.array([.08,.9],dtype=np.float32)[None,:,None],(1,2,3)).copy()
        s=Settings(shadow_tint=.8,shadow_hue=.55)
        y=apply_tints(x,s)
        self.assertTrue(np.allclose(luma(x),luma(y),atol=1e-5))
        self.assertGreater(float(y[0,0,2]),float(y[0,0,0]))
        self.assertTrue(np.allclose(x[0,1],y[0,1],atol=1e-6))
        q=apply_tints(x,Settings(highlight_tint=.8,highlight_hue=.10))
        self.assertTrue(np.allclose(x[0,0],q[0,0],atol=1e-6))
        self.assertGreater(float(q[0,1,0]),float(q[0,1,2]))
    def test_color_export_excludes_grain_and_optics(self):
        rgb=np.full((30,40,3),120,np.uint8)
        s=Settings(shadow_tint=.7,tint=.3)
        a=render(rgb,s,variant="color")
        b=render(rgb,replace(s,grain=1,softness=1,seed=53),variant="color")
        self.assertTrue(np.array_equal(a,b))
        self.assertFalse(np.array_equal(a,rgb))
        self.assertTrue(np.array_equal(render(rgb,Settings(),variant="color"),rgb))
