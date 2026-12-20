from dataclasses import replace
import unittest
import numpy as np
from engine import Settings, flash_pass, render, luma, srgb_to_linear

class AdditiveShadowTests(unittest.TestCase):
    def setUp(self):
        # Synthetic skin-colored material with a broad lighting shadow and
        # a dark detail in its center; no identity or face assumptions.
        self.rgb=np.full((180,240,3),(183,132,108),dtype=np.uint8)
        self.rgb[65:115,60:125]=(90,65,53)
        self.rgb[89:91,90:94]=(12,8,7)
        self.shadow=dict(kind="shadow",x=92/240,y=90/180,rx=32/240,ry=24/180,
                         ref_x=155/240,ref_y=90/180,meters=1.5)
        self.s=Settings(grain=0,shadow_light=.9)

    def test_additive_fill_and_unchanged_reference(self):
        out,mask,added=flash_pass(self.rgb,self.s,[self.shadow],diagnostic=True)
        old=luma(srgb_to_linear(self.rgb))
        new=luma(srgb_to_linear(out))
        self.assertGreater(new[97,91],old[97,91]*1.7)
        self.assertLess(new[97,91],new[90,155])
        np.testing.assert_array_equal(out[:50],self.rgb[:50])
        np.testing.assert_array_equal(out[:,140:],self.rgb[:,140:])
        self.assertEqual(int(mask.max()),0)
        self.assertGreater(int(added.max()),0)
        # A black detail cannot be treated as the same material's missing light.
        self.assertLess(int(out[89,91,0]),25)

    def test_off_invalid_sample_and_overlap(self):
        for s,r in [(replace(self.s,shadow_light=0),self.shadow),
                    (replace(self.s,flash=0),self.shadow),
                    (self.s,dict(self.shadow,ref_x=self.shadow["x"],ref_y=self.shadow["y"])),
                    (self.s,dict(self.shadow,ref_x=float("nan")))]:
            out,_,m=flash_pass(self.rgb,s,[r],diagnostic=True)
            np.testing.assert_array_equal(out,self.rgb)
            self.assertEqual(int(m.max()),0)
        a=render(self.rgb,self.s,[self.shadow],"flash")
        b=render(self.rgb,self.s,[self.shadow,self.shadow],"flash")
        np.testing.assert_array_equal(a,b)

    def test_independent_from_broad_flash(self):
        face=dict(kind="face",x=.5,y=.5,rx=.35,ry=.42,meters=1.5)
        old=render(self.rgb,replace(self.s,shadow_light=0),[face,self.shadow],"flash")
        new=render(self.rgb,self.s,[face,self.shadow],"flash")
        self.assertGreater(int(new[97,91,0]),int(old[97,91,0]))
        np.testing.assert_array_equal(old[:50],new[:50])
        np.testing.assert_array_equal(old[:,140:],new[:,140:])

    def test_dark_skin_reference_and_distance(self):
        rgb=np.full_like(self.rgb,(105,72,52))
        rgb[65:115,60:125]=(50,34,25)
        near=render(rgb,self.s,[self.shadow],"flash")
        far=render(rgb,self.s,[dict(self.shadow,meters=6)],"flash")
        self.assertGreater(int(near[97,91,0]),int(far[97,91,0]))
        self.assertLess(int(near[97,91,0]),105)
        np.testing.assert_array_equal(near[:,140:],rgb[:,140:])

    def test_depth_and_render_diagnostic(self):
        depth=np.full((180,240),.75,dtype=np.float32)
        old=render(self.rgb,replace(self.s,shadow_light=0),[self.shadow],"flash",depth)
        new=render(self.rgb,self.s,[self.shadow],"flash",depth)
        self.assertGreater(int(new[97,91,0]),int(old[97,91,0]))
        np.testing.assert_array_equal(new[:,140:],old[:,140:])
        self.assertGreater(int(render(self.rgb,self.s,[self.shadow],"shadow_map",depth).max()),0)


    def test_fine_luminance_texture_survives_shadow_light(self):
        # A small alternating detail pattern on illuminated vs shadowed
        # skin-colored material, testing relative contrast rather than only
        # brightness. Uniform RGB paint fails this test.
        rgb=np.full_like(self.rgb,(155,110,87))
        yy,xx=np.indices((50,65))
        even=(xx+yy)%2==0
        rgb[65:115,60:125]=np.where(even[...,None],(94,69,54),(80,59,47))
        out=render(rgb,self.s,[self.shadow],"flash")
        y0=luma(srgb_to_linear(rgb))
        y1=luma(srgb_to_linear(out))
        a,b=(slice(86,95),slice(87,96)),(slice(86,95),slice(88,97))
        # Neighbor contrast, in log light; field changes slowly over a pixel.
        c0=np.median(np.abs(np.log(y0[a])-np.log(y0[b])))
        c1=np.median(np.abs(np.log(y1[a])-np.log(y1[b])))
        self.assertGreater(np.median(y1[a]),1.5*np.median(y0[a]))
        self.assertGreater(c1,.85*c0)
        self.assertLess(c1,1.15*c0)

    def test_fine_color_variation_survives_shadow_light(self):
        rgb=np.full_like(self.rgb,(155,110,87))
        yy,xx=np.indices((50,65))
        rgb[65:115,60:125]=np.where(((xx+yy)%2==0)[...,None],(94,64,50),(82,67,61))
        out=render(rgb,self.s,[self.shadow],"flash")
        def chroma_contrast(a):
            linear=srgb_to_linear(a)
            rb=np.log(np.maximum(linear[...,0],1e-6)/np.maximum(linear[...,2],1e-6))
            return np.median(np.abs(rb[86:95,87:96]-rb[86:95,88:97]))
        self.assertGreater(chroma_contrast(out),.85*chroma_contrast(rgb))
        self.assertLess(chroma_contrast(out),1.15*chroma_contrast(rgb))
