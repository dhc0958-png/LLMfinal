import itertools
import unittest

from cushion import config, public


class TestRows(unittest.TestCase):
    def test_clean_row_knows_all_but_rude(self):
        rec = public.clean("좋은 하루", "x", "train").to_record(0)
        names = rec["label_names"]
        self.assertEqual(sum(rec["labels"]), 0)
        self.assertEqual(rec["mask"][names.index("RUDE")], 0)
        self.assertTrue(all(m == 1 for n, m in zip(names, rec["mask"]) if n != "RUDE"))

    def test_toxic_row_marks_unknown(self):
        rec = public.toxic("욕", "x", "train", {"INSULT"}).to_record(0)
        names = rec["label_names"]
        get = lambda arr, n: arr[names.index(n)]
        self.assertEqual(get(rec["labels"], "OFFENSIVE"), 1)
        self.assertEqual(get(rec["labels"], "INSULT"), 1)
        self.assertEqual(get(rec["mask"], "THREAT"), 0)  # 모르는 라벨은 0으로 가르치지 않음
        self.assertEqual(len(rec["labels"]), len(config.classifier_labels()))

    def test_dedupe_keeps_eval_split(self):
        rows = [public.clean("같은  문장", "a", "train"), public.toxic("같은 문장", "b", "test", set())]
        kept, n_dup = public.dedupe(rows)
        self.assertEqual(n_dup, 1)
        self.assertEqual(kept[0].split, "test")


@unittest.skipUnless((public.RAW / "kold").exists() and (public.RAW / "khaters_hf").exists(), "공개 데이터 없음")
class TestLoadersOnRealData(unittest.TestCase):
    def test_spans_inside_text(self):
        for loader in (public.load_kold, public.load_khaters):
            for row in itertools.islice(loader(), 3000):
                for s in row.spans:
                    self.assertTrue(0 <= s["start"] < s["end"] <= len(row.text))
                    self.assertTrue(row.text[s["start"]:s["end"]].strip())

    def test_splits_valid(self):
        for name, loader in public.LOADERS.items():
            for row in itertools.islice(loader(), 500):
                self.assertIn(row.split, public.SPLITS, name)
                self.assertTrue(row.text, name)


if __name__ == "__main__":
    unittest.main()
