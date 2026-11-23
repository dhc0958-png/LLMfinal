"""학습 모델 엔진(LocalModelEngine): 가짜 llama.cpp 서버로 실시간 생성·결과 변환·실패 시 대체를 확인."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cushion import analyzer
from cushion.analyzer import Analyzer, LocalModelEngine

TEXT = "가로등 아직도 꺼져 있냐? 가로등 수리 당장 해. 퇴근 몇 시에 하냐? 앞에서 기다릴게."
ANSWER = json.dumps({
    "cleaned": "가로등이 아직도 꺼져 있습니다. 가로등 수리를 빨리 부탁드립니다.",
    "requirements": {"requests": [{"type": "조치요청", "target": "가로등 수리", "detail": "빠른 수리"}],
                     "facts": ["가로등이 꺼져 있음"], "deadline": "", "location": ""},
    "risk_labels": ["RUDE", "PRIVACY"], "intensity": 4}, ensure_ascii=False)


class FakeLlama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(0, len(ANSWER), 7):
            chunk = {"choices": [{"delta": {"content": ANSWER[i:i + 7]}}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")


class LocalEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        self._pre, analyzer.PRECOMPUTED = analyzer.PRECOMPUTED, analyzer.config.ROOT / "no-such-precomputed.json"

    def tearDown(self):
        analyzer.PRECOMPUTED = self._pre

    def test_stream_and_parse(self):
        an = Analyzer("auto", llama_url=self.url)
        self.assertEqual(an.default, "cushion")
        toks = []
        r = an.analyze(TEXT, on_token=toks.append)
        self.assertEqual("".join(toks), ANSWER)
        self.assertTrue(r["local"])
        self.assertFalse(r["cached"])
        self.assertEqual(r["cleaned"], json.loads(ANSWER)["cleaned"])
        self.assertEqual(r["requirements"]["requests"][0]["target"], "가로등 수리")
        self.assertEqual(r["intensity"], 4)
        # '앞에서 기다릴게' 문장은 정화문에 없으므로 걸러낸 부분으로 표시된다
        flagged = [TEXT[s["start"]:s["end"]] for s in r["spans"]]
        self.assertTrue(any("기다릴게" in f for f in flagged))

    def test_cache_used_first(self):
        eng = LocalModelEngine("http://127.0.0.1:9")   # 꺼진 주소
        eng.cache = {TEXT: {"output": ANSWER, "seconds": 21.0}}
        out = eng.run(TEXT)
        self.assertTrue(out["cached"])
        self.assertEqual(out["gen_seconds"], 21.0)

    def test_falls_back_to_rule_when_server_down(self):
        an = Analyzer("auto", llama_url="http://127.0.0.1:9")
        self.assertNotIn("cushion", an.engines)          # 서버도 미리 만든 결과도 없으면 엔진 목록에서 빠짐
        self.assertEqual(an.analyze(TEXT)["backend"], "rule")


if __name__ == "__main__":
    unittest.main()
