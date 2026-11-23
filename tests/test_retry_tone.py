"""어조 검사에서 떨어진 요청만 다시 생성하는지 (_retry_tone)."""
import unittest

from cushion import pipeline, toxify
from cushion.llm import LLMResult

SEED = {"id": "s1", "channel": "online", "text": "가로등이 꺼져 있습니다. 가로등 수리 부탁드립니다.",
        "requests": [{"type": "조치요청", "target": "가로등 수리", "detail": "가로등 수리"}]}
POLITE = "가로등이 아직도 꺼져 있습니다. 가로등 수리 빨리 해 주세요."
RUDE = "가로등 아직도 꺼져 있냐? 가로등 수리 당장 해."


class StubHF:
    """첫 호출엔 무례 단계도 존댓말(탈락)로, 다음 호출부터는 반말로 답한다."""
    name = "hf"

    def __init__(self):
        self.calls = []

    def run(self, tasks, workers=1):
        self.calls.append([t.custom_id for t in tasks])
        rude_ok = len(self.calls) > 1
        return [LLMResult(t.custom_id, {"text": RUDE if (t.meta["level"] == 2 and rude_ok) else POLITE}, None)
                for t in tasks]


class RetryToneTest(unittest.TestCase):
    def test_only_rejected_are_retried(self):
        backend = StubHF()
        tasks = [toxify.tone_task(SEED, 1), toxify.tone_task(SEED, 2)]
        first = {r.custom_id: r for r in backend.run(tasks)}
        results, retried = pipeline._retry_tone(backend, tasks, first, [SEED], workers=1)
        self.assertEqual(retried, 1)
        self.assertEqual(backend.calls[1], [toxify.tone_key("s1", 2)])   # 존댓말 단계는 다시 요청하지 않음
        self.assertEqual(results[toxify.tone_key("s1", 2)].data["text"], RUDE)
        self.assertEqual(results[toxify.tone_key("s1", 1)].data["text"], POLITE)


if __name__ == "__main__":
    unittest.main()
