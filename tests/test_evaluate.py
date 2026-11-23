import unittest

from cushion import evaluate


class TestSimilarity(unittest.TestCase):
    def test_chrf(self):
        self.assertAlmostEqual(evaluate.chrf("같은 문장입니다", "같은 문장입니다"), 100.0)
        self.assertLess(evaluate.chrf("전혀 다른 말", "같은 문장입니다"), 30)

    def test_containment(self):
        self.assertEqual(evaluate.containment("불법 주차", "불법 주차 차량 단속"), 1.0)
        self.assertEqual(evaluate.containment("협박", "정중한 문장"), 0.0)


class TestParse(unittest.TestCase):
    def test_json_in_code_fence(self):
        pred, ok = evaluate.parse_prediction({"output": '```json\n{"cleaned": "안녕하세요", "risk_labels": []}\n```'})
        self.assertTrue(ok)
        self.assertEqual(pred["cleaned"], "안녕하세요")

    def test_broken_json_falls_back_to_text(self):
        pred, ok = evaluate.parse_prediction({"output": "그냥 문장"})
        self.assertFalse(ok)
        self.assertEqual(pred["cleaned"], "그냥 문장")


class TestScoring(unittest.TestCase):
    GOLD = {
        "id": "x1", "intensity": 3, "labels": ["RUDE", "PROFANITY"], "clean_text": "보도블록 보수를 요청합니다.",
        "text": "아 ㅅㅂ 진짜. 보도블록 보수해.",
        "spans": [{"start": 0, "end": 8, "label": "PROFANITY", "text": "아 ㅅㅂ 진짜."}],
        "requirements": {"requests": [{"type": "조치요청", "target": "보도블록", "detail": "보수"}],
                         "facts": [], "deadline": "", "location": ""},
    }

    def test_oracle_is_perfect(self):
        pred = {"id": "x1", "cleaned": self.GOLD["clean_text"], "requirements": self.GOLD["requirements"],
                "risk_labels": self.GOLD["labels"]}
        res = evaluate.evaluate([self.GOLD], [pred])["overall"]
        self.assertEqual(res["toxic_residual"], 0.0)
        self.assertEqual(res["req_f1"], 1.0)
        self.assertEqual(res["label_f1"], 1.0)

    def test_identity_keeps_toxicity(self):
        pred = {"id": "x1", "cleaned": self.GOLD["text"], "requirements": {}, "risk_labels": []}
        res = evaluate.evaluate([self.GOLD], [pred])["overall"]
        self.assertEqual(res["toxic_residual"], 1.0)
        self.assertEqual(res["lexicon_hit"], 1.0)


if __name__ == "__main__":
    unittest.main()
