import random
import unittest

from cushion.textutil import Injection, has_batchim, inject_phrases, insertion_points, render


class TestJosa(unittest.TestCase):
    def test_has_batchim(self):
        self.assertTrue(has_batchim("주무관"))
        self.assertFalse(has_batchim("담당자"))
        self.assertTrue(has_batchim("선생님"))
        self.assertTrue(has_batchim("3"))   # 삼
        self.assertFalse(has_batchim("2"))  # 이

    def test_render_josa(self):
        self.assertEqual(render("{title:이라는/라는} 사람", {"title": "주무관"}), "주무관이라는 사람")
        self.assertEqual(render("{title:이라는/라는} 사람", {"title": "담당자"}), "담당자라는 사람")
        self.assertEqual(render("{org} 사람들", {"org": "구청"}), "구청 사람들")

    def test_render_missing_key(self):
        with self.assertRaises(KeyError):
            render("{title}", {})


class TestInject(unittest.TestCase):
    TEXT = "첫 문장입니다. 두 번째 문장이에요! 마지막 문장"

    def test_insertion_points(self):
        pts = insertion_points(self.TEXT)
        self.assertEqual(pts[0], 0)
        self.assertEqual(pts[-1], len(self.TEXT))
        self.assertIn(self.TEXT.index("두"), pts)

    def test_spans_match_text(self):
        for seed in range(200):
            rng = random.Random(seed)
            injs = [Injection("욕설 문구.", "PROFANITY", "t"), Injection("협박 문구.", "THREAT", "t"),
                    Injection("모욕 문구?", "INSULT", "t")][: 1 + seed % 3]
            out, spans = inject_phrases(self.TEXT, injs, rng)
            self.assertEqual(len(spans), len(injs))
            for s in spans:
                self.assertEqual(out[s["start"]:s["end"]], s["text"])
            # 원문 글자는 순서대로 모두 남아 있어야 한다
            rest = out
            for s in sorted(spans, key=lambda s: -s["start"]):
                rest = rest[: s["start"]] + rest[s["end"]:]
            self.assertEqual(rest.replace(" ", ""), self.TEXT.replace(" ", ""))

    def test_no_injection(self):
        out, spans = inject_phrases(self.TEXT, [], random.Random(0))
        self.assertEqual(out, self.TEXT)
        self.assertEqual(spans, [])


if __name__ == "__main__":
    unittest.main()
