import itertools
import unittest

from cushion import config
from cushion.textutil import render


class TestTemplates(unittest.TestCase):
    def test_lexicons_loaded_from_configs(self):
        for name in ("profanity", "intensifier", "insult"):
            words = config.lexicon(name)
            self.assertTrue(words, name)
            self.assertFalse(any(w.startswith("#") for w in words), name)

    def test_every_template_renders_with_every_word(self):
        """모든 템플릿 × 모든 사전 단어 × 모든 직함·기관 조합이 빈 자리 없이 채워지는지."""
        tpl = config.templates()
        lex = {k: config.lexicon(n) for k, n in (("p", "profanity"), ("a", "intensifier"), ("i", "insult"))}
        n = 0
        for group, ph in tpl["placeholders"].items():
            for label, templates in tpl["templates"].items():
                for t in templates:
                    for title, org in itertools.product(ph["title"], ph["org"]):
                        for p, a, i in zip(lex["p"], itertools.cycle(lex["a"]), itertools.cycle(lex["i"])):
                            out = render(t, {"title": title, "org": org, "p": p, "a": a, "i": i})
                            self.assertNotIn("{", out, f"{label}: {t}")
                            self.assertNotIn("}", out, f"{label}: {t}")
                            n += 1
        self.assertGreater(n, 0)

    def test_every_toxicity_label_has_templates(self):
        tpl = config.templates()["templates"]
        for label in config.toxicity_labels():
            if label != "RUDE":  # 무례는 LLM이 어조로 표현
                self.assertTrue(tpl.get(label), label)


if __name__ == "__main__":
    unittest.main()
