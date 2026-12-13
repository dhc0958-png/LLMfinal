"""담당자 대시보드 데모 서버 (추가 설치 없이 파이썬 기본 웹서버로 동작).

  python -m cushion.demo                       # → http://127.0.0.1:8765 (모델 파일이 있으면 자동으로 켬)
  python -m cushion.demo --backend rule        # 엔진 고정 (auto | cushion | rule | claude)
  python -m cushion.demo --precompute          # 예시 민원을 모델로 미리 생성 → demo/precomputed.json

학습한 민원 쿠션 3B(models/cushion-3b-q4_k_m.gguf)가 있으면 tools/llama.cpp 의 llama-server 를 함께 켜서
인터넷 없이 이 노트북 CPU 에서 처리합니다. 이 컴퓨터 안에서만 열리도록 127.0.0.1 에만 붙습니다.
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from . import config
from .analyzer import PRECOMPUTED, Analyzer, LocalModelEngine, load_examples

MODEL = config.ROOT / "models" / "cushion-3b-q4_k_m.gguf"
LLAMA_SERVER = config.ROOT / "tools" / "llama.cpp" / "bin" / "llama-server.exe"
LLAMA_PORT = 8081

STATIC = (config.ROOT / "demo" / "static").resolve()
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json; charset=utf-8"}
MAX_CHARS = 3000
# 담당자가 고친 판정 (나중에 분류기를 다시 학습할 정답 후보). 원문이 들어 있으므로 outputs/ 아래(깃 제외)에만 둔다.
FEEDBACK = config.ROOT / "outputs" / "feedback" / "corrections.jsonl"
_feedback_lock = threading.Lock()
# 담당자가 '관리자에게 신고 요청'을 누른 신고서 (원문이 들어 있으므로 역시 outputs/ 아래에만)
REPORTS = config.ROOT / "outputs" / "reports" / "reports.jsonl"


def save_feedback(rec: dict) -> int:
    """정정 한 건을 덧붙이고 지금까지 모인 건수를 돌려준다."""
    rec = {"saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock:
        with FEEDBACK.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with FEEDBACK.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())


def load_reports() -> list[dict]:
    """저장된 신고를 최근 것부터 돌려준다."""
    if not REPORTS.exists():
        return []
    rows = []
    with REPORTS.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows[::-1]


def save_report(rec: dict) -> dict:
    """신고 한 건에 번호를 붙여 덧붙이고, 저장한 기록을 돌려준다."""
    REPORTS.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_lock:
        n = len(load_reports()) + 1
        rec = {"no": n, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "신고 요청", **rec}
        with REPORTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


class Handler(BaseHTTPRequestHandler):
    analyzer: Analyzer

    def log_message(self, fmt, *args):  # 요청마다 찍히는 로그는 생략
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), TYPES[".json"])

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/status":
            return self._json(self.analyzer.status())
        if path == "/api/examples":
            return self._json(load_examples())
        if path == "/api/reports":
            return self._json(load_reports()[:200])
        if path == "/api/labels":
            return self._json([{k: t[k] for k in ("id", "name", "severity")} for t in config.taxonomy()["toxicity"]])
        target = (STATIC / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if STATIC not in target.parents or not target.is_file():
            return self._json({"error": "not found"}, 404)
        self._send(200, target.read_bytes(), TYPES.get(target.suffix, "application/octet-stream"))

    def do_POST(self):
        if self.path not in ("/api/analyze", "/api/analyze_stream", "/api/feedback", "/api/report"):
            return self._json({"error": "not found"}, 404)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "JSON 형식이 아닙니다."}, 400)
        if self.path == "/api/feedback":
            return self._feedback(body)
        if self.path == "/api/report":
            return self._report(body)
        text = (body.get("text") or "").strip()
        if not text:
            return self._json({"error": "민원 내용이 비어 있습니다."}, 400)
        if len(text) > MAX_CHARS:
            return self._json({"error": f"{MAX_CHARS}자 이하로 입력하세요."}, 400)
        if self.path == "/api/analyze_stream":
            return self._stream(text, body.get("backend"), bool(body.get("live")))
        try:
            return self._json(self.analyzer.analyze(text, body.get("backend")))
        except Exception as e:  # 데모가 멈추지 않도록 오류를 화면에 보여 준다
            return self._json({"error": f"분석 중 오류: {e}"}, 500)

    def _feedback(self, body: dict) -> None:
        """판정 정정: 원문·모델 판정·담당자가 고친 판정을 함께 저장."""
        labels = {t["id"] for t in config.taxonomy()["toxicity"]}
        original = str(body.get("original") or "")
        sents = body.get("sentences") or []
        if not original or len(original) > MAX_CHARS or not isinstance(sents, list) or len(sents) > 100:
            return self._json({"error": "정정 내용이 올바르지 않습니다."}, 400)
        clean_sents = []
        for x in sents:
            pred = [l for l in x.get("predicted", []) if l in labels]
            corr = [l for l in x.get("corrected", []) if l in labels]
            clean_sents.append({"text": str(x.get("text", ""))[:MAX_CHARS], "predicted": pred, "corrected": corr})
        rec = {
            "channel": str(body.get("channel") or "")[:50],
            "engine": str(body.get("engine") or "")[:80],
            "original": original,
            "predicted_intensity": int(body.get("predicted_intensity", 0)),
            "corrected_intensity": max(0, min(4, int(body.get("corrected_intensity", 0)))),
            "sentences": clean_sents,
            "changed": any(set(x["predicted"]) != set(x["corrected"]) for x in clean_sents)
            or int(body.get("predicted_intensity", 0)) != int(body.get("corrected_intensity", 0)),
            "note": str(body.get("note") or "")[:500],
        }
        try:
            n = save_feedback(rec)
        except OSError as e:
            return self._json({"error": f"저장하지 못했습니다: {e}"}, 500)
        return self._json({"saved": n, "changed": rec["changed"]})

    def _report(self, body: dict) -> None:
        """신고 요청: 신고서 초안과 요약 정보를 저장 (실제 기관 전송은 하지 않음)."""
        original = str(body.get("original") or "")
        report = str(body.get("body") or "")
        if not original or len(original) > MAX_CHARS or not report or len(report) > 4 * MAX_CHARS:
            return self._json({"error": "신고 내용이 올바르지 않습니다."}, 400)
        short = lambda v, n=200: str(v or "")[:n]
        rec = {
            "channel": short(body.get("channel"), 50),
            "title": short(body.get("title"), 80),
            "intensity": max(0, min(4, int(body.get("intensity", 0)))),
            "labels": [short(x, 30) for x in (body.get("labels") or [])][:10],
            "flagged": [{"label": short(x.get("label"), 30), "text": short(x.get("text"), 300)}
                        for x in (body.get("flagged") or []) if isinstance(x, dict)][:20],
            "laws": [short(x, 120) for x in (body.get("laws") or [])][:10],
            "original": original,
            "body": report,
        }
        try:
            saved = save_report(rec)
        except OSError as e:
            return self._json({"error": f"저장하지 못했습니다: {e}"}, 500)
        return self._json({"no": saved["no"], "saved_at": saved["saved_at"], "total": saved["no"]})

    def _stream(self, text: str, backend: str | None, live: bool) -> None:
        """모델이 쓰는 글자를 한 줄 JSON(NDJSON)으로 바로바로 보내고, 마지막 줄에 전체 결과를 보낸다."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True

        def emit(obj) -> None:
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            eng = self.analyzer.engines.get("cushion")
            if live and eng:   # '실시간으로 다시' — 미리 만든 결과를 쓰지 않는다
                cache, eng.cache = eng.cache, {}
                try:
                    res = self.analyzer.analyze(text, backend, on_token=lambda t: emit({"t": t}))
                finally:
                    eng.cache = cache
            else:
                res = self.analyzer.analyze(text, backend, on_token=lambda t: emit({"t": t}))
            emit({"result": res})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                emit({"error": f"분석 중 오류: {e}"})
            except OSError:
                pass


def start_llama(model: Path, threads: int) -> subprocess.Popen | None:
    """llama.cpp 서버를 켜고 모델을 다 불러올 때까지 기다린다."""
    if not (model.exists() and LLAMA_SERVER.exists()):
        return None
    url = f"http://127.0.0.1:{LLAMA_PORT}"
    try:  # 이미 켜져 있으면 그대로 쓴다
        with urlopen(f"{url}/health", timeout=2):
            return None
    except OSError:
        pass
    log = open(config.ROOT / "tools" / "llama-server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(LLAMA_SERVER), "-m", str(model), "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
                             "-c", "4096", "-t", str(threads), "--no-webui"],
                            stdout=log, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    atexit.register(proc.terminate)
    print("  민원 쿠션 3B 모델을 불러오는 중…", flush=True)
    for _ in range(120):
        try:
            with urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            if proc.poll() is not None:
                print(f"  llama-server 가 꺼졌습니다. tools/llama-server.log 를 확인하세요.")
                return None
        time.sleep(1)
    return proc


def precompute() -> None:
    """예시 민원을 학습 모델로 미리 생성해 저장 (발표 때 기다림 없이 바로 보여 주고, 실패하면 대신 씀)."""
    eng = LocalModelEngine()
    if not eng.online():
        raise SystemExit("llama-server 가 꺼져 있습니다. 먼저 `python -m cushion.demo` 를 켜 두거나 모델 파일을 확인하세요.")
    out = {}
    for ex in load_examples():
        t0 = time.time()
        raw = eng.generate(ex["text"])
        secs = time.time() - t0
        LocalModelEngine.parse(ex["text"], raw)   # JSON 이 깨졌으면 여기서 알려 줌
        out[ex["text"]] = {"output": raw, "seconds": round(secs, 1)}
        print(f"  {ex['id']} {ex['title']}: {secs:.1f}초, {len(raw)}자", flush=True)
    PRECOMPUTED.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {PRECOMPUTED} ({len(out)}건)")


def main() -> None:
    ap = argparse.ArgumentParser(description="민원 쿠션 대시보드 데모")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backend", default="auto", choices=["auto", "cushion", "rule", "claude"])
    ap.add_argument("--model", default=str(MODEL), help="민원 쿠션 GGUF 파일")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--precompute", action="store_true", help="예시 민원을 미리 생성해 demo/precomputed.json 에 저장")
    args = ap.parse_args()
    os.environ.setdefault("USE_TF", "0")   # 분류기 불러올 때 TensorFlow 까지 읽지 않게 (켜는 시간 단축)

    start_llama(Path(args.model), args.threads)
    if args.precompute:
        return precompute()
    Handler.analyzer = Analyzer(args.backend)
    st = Handler.analyzer.status()
    print(f"민원 쿠션 데모: http://{args.host}:{args.port}")
    print(f"  엔진: {', '.join(e['title'] for e in st['engines'])} (기본 {st['default']})"
          f"{' + 학습 분류기' if st['classifier'] else ''}")
    print(f"  학습 모델 서버: {'켜짐' if st['local_online'] else '꺼짐'} · 미리 만든 결과 {st['precomputed']}건")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
