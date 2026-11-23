import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from cushion import demo
from cushion.analyzer import Analyzer, load_examples


class TestRuleAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.an = Analyzer("rule")
        cls.ex = {e["id"]: e for e in load_examples()}
        cls.res = {k: cls.an.analyze(e["text"], "rule") for k, e in cls.ex.items()}

    def labels(self, key):
        return {l["id"] for l in self.res[key]["labels"]}

    def test_polite_complaint_untouched(self):
        r = self.res["ex1"]
        self.assertEqual(r["intensity"], 0)
        self.assertEqual(r["labels"], [])
        self.assertEqual(r["cleaned"], self.ex["ex1"]["text"])

    def test_legit_escalation_kept(self):
        for key in ("ex2", "ex7"):
            r = self.res[key]
            self.assertTrue(r["legit"], key)
            for phrase in r["legit"]:
                self.assertIn(phrase, r["cleaned"], key)

    def test_threats_removed_requests_kept(self):
        r = self.res["ex5"]
        self.assertEqual(r["intensity"], 4)
        self.assertIn("THREAT", self.labels("ex5"))
        self.assertNotIn("가만 안 둔", r["cleaned"])
        self.assertTrue(r["requirements"]["requests"])
        self.assertGreaterEqual(r["filter_compare"]["missed_threats"], 1)

    def test_expected_labels(self):
        self.assertIn("PRIVACY", self.labels("ex6"))
        self.assertIn("SEXUAL", self.labels("ex6"))
        self.assertIn("INTIMIDATION", self.labels("ex7"))
        self.assertIn("DISCRIMINATION", self.labels("ex8"))
        self.assertIn("PROFANITY", self.labels("ex4"))

    def test_rude_filler_and_stalking_removed(self):
        text = ("야 몇 번을 말해야 알아듣냐? 우리 집 앞 가로등이 2주째 꺼져 있다. 이번 주 안에 고쳐 줘. "
                "너 같은 게 무슨 공무원이냐. 퇴근 몇 시에 하냐? 앞에서 기다릴게.")
        r = self.an.analyze(text, "rule")
        self.assertEqual(r["cleaned"], "우리 집 앞 가로등이 2주째 꺼져 있습니다. 이번 주 안에 고쳐 주세요.")
        self.assertEqual(r["requirements"]["deadline"], "이번 주 안")
        self.assertIn("PRIVACY", {l["id"] for l in r["labels"]})

    def test_spans_inside_text(self):
        for key, r in self.res.items():
            for s in r["spans"]:
                self.assertTrue(0 <= s["start"] < s["end"] <= len(r["original"]), key)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        demo.Handler.analyzer = Analyzer("rule")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), demo.Handler)
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def get(self, path):
        with urllib.request.urlopen(self.base + path) as r:
            return r.status, r.headers.get("Content-Type"), r.read()

    def test_pages_and_api(self):
        status, ctype, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("민원 쿠션".encode(), body)
        for path in ("/app.js", "/style.css"):
            self.assertEqual(self.get(path)[0], 200)
        self.assertEqual(json.loads(self.get("/api/status")[2])["default"], "rule")
        self.assertEqual(len(json.loads(self.get("/api/examples")[2])), 8)

    def test_analyze(self):
        req = urllib.request.Request(self.base + "/api/analyze", method="POST",
                                     data=json.dumps({"text": "아 ㅅㅂ 진짜. 가로등 고쳐 줘."}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            out = json.loads(r.read())
        self.assertEqual(out["intensity"], 3)
        self.assertNotIn("ㅅㅂ", out["cleaned"])

    def test_rejects_empty_and_traversal(self):
        req = urllib.request.Request(self.base + "/api/analyze", method="POST", data=b'{"text": ""}')
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req)
        self.assertEqual(cm.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(self.base + "/../cushion/config.py")
        self.assertEqual(cm.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
