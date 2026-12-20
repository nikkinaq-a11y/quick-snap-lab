import unittest, io
import numpy as np
from PIL import Image
from engine import Settings,render,render_all,subject_mask,flash_pass,film_pass,srgb_to_linear,linear_to_srgb,to_u8,flash_fields,grain_pass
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
    def test_grain_has_neutral_defaults_and_zero_is_identity(self):
        flat=np.full((256,256,3),128,np.uint8)
        self.assertTrue(np.array_equal(flat,grain_pass(flat,Settings(grain=0))))
        self.assertTrue(np.array_equal(flat,film_pass(flat,Settings(grain=0))))
        grain=grain_pass(flat,Settings(grain=.5,grain_color=0))
        self.assertEqual(grain.shape,flat.shape)
        self.assertTrue(np.array_equal(grain[...,0],grain[...,1]))
        self.assertLess(abs(float(grain.mean())-128),1)
        self.assertGreater(float(grain.std()),2)
    def test_grain_size_changes_spatial_correlation(self):
        flat=np.full((800,1000,3),128,np.uint8)
        def corr(size):
            grain=grain_pass(flat,Settings(grain=.55,grain_size=size,grain_color=0))[...,0].astype(float)
            return np.corrcoef(grain[:,:-1].ravel(),grain[:,1:].ravel())[0,1]
        self.assertGreater(corr(1),corr(0)+.15)
    def test_inverse_square_distance(self):
        near=[dict(x=.5,y=.5,rx=.3,ry=.3,meters=1.5)]
        far=[dict(x=.5,y=.5,rx=.3,ry=.3,meters=3)]
        _,a,_=flash_fields(self.rgb.shape,near)
        _,b,_=flash_fields(self.rgb.shape,far)
        self.assertAlmostEqual(float(a[60,90]/b[60,90]),4,places=5)
        self.assertGreater(flash_pass(self.rgb,Settings(),near)[0][60,90].mean(),
                           flash_pass(self.rgb,Settings(),far)[0][60,90].mean())
    def test_outline_and_face_regions(self):
        outline=dict(points=[dict(x=.2,y=.2),dict(x=.8,y=.2),dict(x=.8,y=.8),dict(x=.2,y=.8)],meters=1.5)
        face=dict(x=.5,y=.45,rx=.1,ry=.15,meters=1.5,kind="face")
        matte,b,face_field=flash_fields(self.rgb.shape,[outline,face])
        self.assertGreater(matte[60,90],.95)
        self.assertLess(matte[0,0],.01)
        self.assertGreater(face_field[54,90],.9)
        self.assertLess(face_field[85,48],.01)
        self.assertAlmostEqual(float(b[54,90]),1,places=4)
    def test_face_fill_reduces_local_shadow_contrast(self):
        face=np.full((200,200,3),150,np.uint8)
        face[90:110,85:115,:]=90
        subject=dict(x=.5,y=.5,rx=.45,ry=.45,meters=1.5)
        facial=dict(**subject,kind="face")
        nofill=flash_pass(face,Settings(fill=0),[subject,facial])[0]
        filled=flash_pass(face,Settings(fill=1),[subject,facial])[0]
        self.assertGreater(filled[100,100].mean(),nofill[100,100].mean()+3)
        self.assertLess(filled[100,100].mean(),filled[70,100].mean())
        self.assertLess(abs(filled[70,100].mean()-nofill[70,100].mean()),4)
    def test_invalid_region_does_not_crash(self):
        self.assertFalse(np.any(subject_mask(self.rgb.shape,[{"meters":float("nan")},{"points":[{}, {}, {}]}])))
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
