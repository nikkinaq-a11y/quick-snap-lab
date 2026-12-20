import base64
import io
import json
import threading
import unittest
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
        for key in ("original","film","flash","both","mask"):
            raw=base64.b64decode(results[key].split(",",1)[1])
            im=Image.open(io.BytesIO(raw))
            self.assertEqual(im.size,(160,120))
            im.verify()
        exported=self.request("/api/export",json.dumps({**params,"variant":"both","format":"png"}).encode())
        self.assertEqual(Image.open(io.BytesIO(exported)).size,(160,120))
        grain=self.request("/api/export",json.dumps({**params,"variant":"grain","format":"png"}).encode())
        self.assertEqual(Image.open(io.BytesIO(grain)).size,(160,120))
        self.assertTrue(json.loads(self.request("/api/clear",json.dumps({"token":data["token"]}).encode()))["ok"])

if __name__=="__main__":unittest.main()
