import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from cushion import config, dataset, jsonl, toxify
from cushion.llm import MockBackend
from cushion.pipeline import SAMPLES, _seed_records, _toxic_records, generate_seeds, generate_toxic
from cushion.seeds import plan_seed_tasks


class TestMockPipeline(unittest.TestCase):
    def setUp(self):
        self.samples = list(jsonl.read(SAMPLES))
        self.backend = MockBackend(self.samples)

    def _run(self, n=120, variants="one"):
        tasks = plan_seed_tasks(n, self.samples, random.Random(0))
        metas = {t.custom_id: t.meta for t in tasks}
        seeds, fails, rejected = _seed_records(self.backend.run(tasks), metas, "mock")
        self.assertFalse(fails)
        self.assertFalse(rejected)
        plans = {s["id"]: toxify.plans_for(s, variants) for s in seeds}
        self.tone_task_count = len(toxify.tone_tasks(seeds, plans))
        toned = {r.custom_id: r for r in self.backend.run(toxify.tone_tasks(seeds, plans))}
        records, fails, rejected = _toxic_records(seeds, plans, toned, "mock")
        self.assertFalse(fails)
        self.assertFalse(rejected)
        return seeds, records

    def test_counts_and_consistency(self):
        seeds, records = self._run()
        self.assertEqual(len(seeds), 120)
        self.assertEqual(len(records), 120)
        self.assertEqual(dataset.check(records), [])

    def test_all_variants_multiply_data_cheaply(self):
        seeds, records = self._run(30, "all")
        levels = config.synth()["toxify"]["all_levels"]
        self.assertEqual(len(records), 30 * len(levels))
        self.assertEqual(len({r["id"] for r in records}), len(records))
        self.assertLessEqual(self.tone_task_count, 2 * 30)  # 어조 단계별 1번씩만 LLM 호출
        for sid, group in self._group(records).items():
            self.assertEqual(sorted(r["intensity"] for r in group), sorted(levels))
        self.assertEqual(dataset.check(records), [])

    @staticmethod
    def _group(records):
        out = {}
        for r in records:
            out.setdefault(r["seed_id"], []).append(r)
        return out

    def test_all_intensities_and_labels_appear(self):
        _, records = self._run(400)
        self.assertEqual({r["intensity"] for r in records}, {0, 1, 2, 3, 4})
        seen = {l for r in records for l in r["labels"]}
        self.assertEqual(seen, set(config.toxicity_labels()))

    def test_plan_is_deterministic(self):
        seed = {"id": "s-traffic-00001-0", "domain": "traffic", "channel": "online"}
        self.assertEqual(toxify.plan_for(seed), toxify.plan_for(seed))
        self.assertEqual(toxify.plans_for(seed, "all"), toxify.plans_for(seed, "all"))

    def test_legit_escalation_kept_in_target(self):
        _, records = self._run(400)
        legit = [r for r in records if r["legit_escalation"]]
        self.assertTrue(legit)
        for r in legit:
            phrase = [s for s in r["spans"] if s["label"] == "LEGIT_ESCALATION"][-1]["text"]
            self.assertTrue(r["clean_text"].endswith(phrase))
            self.assertNotIn("LEGIT_ESCALATION", r["labels"])

    def test_split_groups_by_seed(self):
        self.assertEqual(dataset.split_of("abc", 0.1, 0.1), dataset.split_of("abc", 0.1, 0.1))


class TestResume(unittest.TestCase):
    """Colab 이 끊겨도 이어서 만들 수 있는지 (append)."""

    def setUp(self):
        self.backend = MockBackend(list(jsonl.read(SAMPLES)))
        self.tmp = Path(tempfile.mkdtemp())

    def test_seeds_append_keeps_ids_unique(self):
        out = self.tmp / "seeds.jsonl"
        generate_seeds(self.backend, 15, out, append=True, tag="a")
        generate_seeds(self.backend, 15, out, append=True, tag="b")
        rows = list(jsonl.read(out))
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertGreater(len(rows), 15)

    def test_toxic_resumes_where_it_stopped(self):
        seeds, out = self.tmp / "seeds.jsonl", self.tmp / "toxic.jsonl"
        generate_seeds(self.backend, 30, seeds, tag="")
        n_seeds = len(list(jsonl.read(seeds)))
        first = generate_toxic(self.backend, seeds, out, append=True, limit=10, variants="all")
        second = generate_toxic(self.backend, seeds, out, append=True, limit=10, variants="all")
        self.assertEqual(first["remaining"], n_seeds - 10)
        self.assertEqual(second["remaining"], n_seeds - 20)
        rows = list(jsonl.read(out))
        self.assertEqual(len({r["seed_id"] for r in rows}), 20)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["seed_id"] for r in rows).most_common(1)[0][1],
                         len(config.synth()["toxify"]["all_levels"]))


if __name__ == "__main__":
    unittest.main()
