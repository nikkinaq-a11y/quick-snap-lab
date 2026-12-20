import unittest, io
import numpy as np
from PIL import Image
from engine import Settings,render,render_all,subject_mask,flash_pass,film_pass,srgb_to_linear,linear_to_srgb,to_u8
from app import decode_photo

class EngineTests(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[:120,:180]
        self.rgb=np.stack([65+x*.7,50+y*.7,45+x*.3+y*.4],axis=-1).astype(np.uint8)
        self.regions=[dict(x=.55,y=.5,rx=.3,ry=.3)]
    def test_srgb_roundtrip(self):
        self.assertTrue(np.array_equal(self.rgb,to_u8(linear_to_srgb(srgb_to_linear(self.rgb)))))
    def test_zero_strength(self):
        s=Settings(film=0,flash=0)
        for mode in ["film","flash","both"]:
            self.assertTrue(np.array_equal(self.rgb,render(self.rgb,s,self.regions,mode)))
    def test_no_mask(self):
        self.assertTrue(np.array_equal(self.rgb,render(self.rgb,Settings(),[],"flash")))
    def test_region_union(self):
        a=subject_mask(self.rgb.shape,self.regions)
        b=subject_mask(self.rgb.shape,self.regions*2)
        self.assertTrue(np.array_equal(a,b))
        self.assertGreater(a[60,99],.95)
        self.assertEqual(a[0,0],0)
    def test_local_fill(self):
        a,_=flash_pass(self.rgb,Settings(),self.regions)
        self.assertGreater(a[60,99].mean(),self.rgb[60,99].mean())
        self.assertLess(a[0,0].mean(),self.rgb[0,0].mean())
    def test_reproducible_grain(self):
        self.assertTrue(np.array_equal(film_pass(self.rgb,Settings()),film_pass(self.rgb,Settings())))
        self.assertFalse(np.array_equal(film_pass(self.rgb,Settings()),film_pass(self.rgb,Settings(seed=43))))
    def test_outputs_and_nonmutating(self):
        before=self.rgb.copy()
        results=render_all(self.rgb,Settings(),self.regions)
        for k in ["original","film","flash","both"]:
            self.assertEqual(results[k].shape,self.rgb.shape)
            self.assertEqual(results[k].dtype,np.uint8)
        self.assertEqual(results["mask"].shape,self.rgb.shape[:2])
        self.assertTrue(np.array_equal(before,self.rgb))
        self.assertTrue(np.array_equal(results["both"],render(self.rgb,Settings(),self.regions)))
    def test_decode(self):
        stream=io.BytesIO()
        Image.fromarray(self.rgb).save(stream,format="PNG")
        im,size=decode_photo(stream.getvalue())
        self.assertEqual(size,(180,120))
        self.assertEqual(im.mode,"RGB")
    def test_settings_validation(self):
        p=Settings.from_dict({"film":2,"warmth":-22,"grain":float("nan")})
        self.assertEqual(p.film,1)
        self.assertEqual(p.warmth,-1)
        self.assertEqual(p.grain,Settings().grain)

if __name__=="__main__":unittest.main()
