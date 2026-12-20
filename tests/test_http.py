import base64
import io
import json
import threading
import unittest
from unittest.mock import patch
import numpy as np
import urllib.request
from http.server import ThreadingHTTPServer
from PIL import Image
from app import Handler

class LocalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        cls.url=f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self,path,body=None):
        with urllib.request.urlopen(urllib.request.Request(self.url+path,data=body),timeout=15) as response:
            return response.read()

    def test_load_compare_export_clear(self):
        self.assertIn(b"QuickSnap",self.request("/"))
        b=io.BytesIO()
        Image.new("RGB",(160,120),(105,92,85)).save(b,format="PNG")
        data=json.loads(self.request("/api/load",b.getvalue()))
        params={"token":data["token"],"settings":{"grain":0},"regions":[{"x":.5,"y":.5,"rx":.2,"ry":.3,"kind":"face","meters":1.5},{"points":[{"x":.2,"y":.2},{"x":.8,"y":.2},{"x":.8,"y":.8},{"x":.2,"y":.8}],"meters":1.8}]}
        results=json.loads(self.request("/api/process",json.dumps(params).encode()))
        for key in ("original","film","flash","both","mask","shadow_map"):
            raw=base64.b64decode(results[key].split(",",1)[1])
            im=Image.open(io.BytesIO(raw))
            self.assertEqual(im.size,(160,120))
            im.verify()
        exported=self.request("/api/export",json.dumps({**params,"variant":"both","format":"png"}).encode())
        self.assertEqual(Image.open(io.BytesIO(exported)).size,(160,120))
        grain=self.request("/api/export",json.dumps({**params,"variant":"grain","format":"png"}).encode())
        self.assertEqual(Image.open(io.BytesIO(grain)).size,(160,120))
        self.assertTrue(json.loads(self.request("/api/clear",json.dumps({"token":data["token"]}).encode()))["ok"])

    def test_additive_shadow_http(self):
        source=np.full((120,160,3),(165,120,95),dtype=np.uint8)
        source[45:75,35:75]=(80,57,46)
        b=io.BytesIO();Image.fromarray(source).save(b,format="PNG")
        photo=json.loads(self.request("/api/load",b.getvalue()))
        region={"kind":"shadow","x":55/160,"y":60/120,"rx":20/160,"ry":15/120,"ref_x":105/160,"ref_y":60/120,"meters":1.5}
        params={"token":photo["token"],"settings":{"grain":0},"regions":[region]}
        result=json.loads(self.request("/api/process",json.dumps(params).encode()))
        raw=base64.b64decode(result["shadow_map"].split(",",1)[1])
        self.assertGreater(np.array(Image.open(io.BytesIO(raw))).max(),0)
        exported=self.request("/api/export",json.dumps({**params,"variant":"flash","format":"png"}).encode())
        out=np.array(Image.open(io.BytesIO(exported)))
        self.assertGreater(int(out[60,55,0]),int(source[60,55,0]))
        np.testing.assert_array_equal(out[:,90:],source[:,90:])
        self.request("/api/clear",json.dumps({"token":photo["token"]}).encode())

    def test_depth_import_process_and_clear(self):
        b=io.BytesIO();Image.new("RGB",(160,120),(105,92,85)).save(b,format="PNG")
        photo=json.loads(self.request("/api/load",b.getvalue()))
        token=photo["token"]
        d=np.tile(np.linspace(65535,0,160).astype(np.uint16),(120,1))
        b=io.BytesIO();Image.fromarray(d).save(b,format="PNG")
        depth=json.loads(self.request("/api/depth/import?token="+token,b.getvalue()))
        self.assertIn("Imported",depth["source"])
        params={"token":token,"settings":{"grain":0,"depth_enabled":1},"regions":[]}
        result=json.loads(self.request("/api/process",json.dumps(params).encode()))
        self.assertTrue(result["depth_active"])
        self.assertIn("normals",result)
        self.assertNotEqual(result["flash"],result["original"])
        export=self.request("/api/export",json.dumps({**params,"variant":"color","format":"png"}).encode())
        self.assertEqual(Image.open(io.BytesIO(export)).size,(160,120))
        self.assertTrue(json.loads(self.request("/api/depth/clear",json.dumps({"token":token}).encode()))["ok"])
        result=json.loads(self.request("/api/process",json.dumps(params).encode()))
        self.assertNotIn("normals",result)
        # Mock only the optional inference function: exercise HTTP wiring without
        # claiming that pretrained weights were downloaded or inference ran.
        with patch("depth_estimator.available",return_value=True),patch("depth_estimator.estimate_relative_depth",return_value=d.astype(np.float32)/65535) as mock:
            result=json.loads(self.request("/api/depth/estimate",json.dumps({"token":token}).encode()))
            self.assertIn("Depth Anything",result["source"])
            mock.assert_called_once()
        self.request("/api/clear",json.dumps({"token":token}).encode())

if __name__=="__main__":unittest.main()
