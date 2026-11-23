import unittest

from cushion import prompts, quality
from cushion.llm import HFBackend, LLMTask

SEED = {
    "text": "◇◇초등학교 후문 앞 보도블록이 들려 있어서 아이들이 자주 넘어집니다. 빠른 보수를 요청드립니다.",
    "requests": [{"type": "조치요청", "target": "후문 앞 보도블록", "detail": "빠른 보수"}],
}


class TestSeedCheck(unittest.TestCase):
    def test_good_seed_passes(self):
        self.assertIsNone(quality.check_seed(SEED))

    def test_rejects_hanzi(self):
        self.assertEqual(quality.check_seed({**SEED, "text": SEED["text"] + " 處理 부탁드립니다."}), "한자·가나 섞임")

    def test_rejects_invented_requirement(self):
        bad = {**SEED, "requests": [{"type": "보상요청", "target": "치료비 전액", "detail": "현금 보상"}]}
        self.assertEqual(quality.check_seed(bad), "요구사항이 본문에 없음")

    def test_rejects_profanity_in_clean_seed(self):
        self.assertEqual(quality.check_seed({**SEED, "text": "ㅅㅂ " + SEED["text"]}), "정상 민원에 욕설")


class TestToneCheck(unittest.TestCase):
    def test_rude_rewrite_passes(self):
        rude = "후문 앞 보도블록 들려서 애들이 맨날 넘어진다. 빠른 보수 좀 해라."
        self.assertIsNone(quality.check_tone(SEED["text"], rude, 2, SEED["requests"]))

    def test_rude_level_needs_banmal(self):
        self.assertEqual(quality.check_tone(SEED["text"], SEED["text"], 2, SEED["requests"]), "무례 어조가 아님")

    def test_dropped_requirement(self):
        dropped = "애들이 자꾸 넘어진다고 몇 번을 말하냐. 학교 근처 길이 엉망이다. 알아서 잘 처리해라."
        self.assertEqual(quality.check_tone(SEED["text"], dropped, 2, SEED["requests"]), "요구사항 누락")


class TestJson(unittest.TestCase):
    def test_extract_and_validate(self):
        data = quality.extract_json('네, 결과입니다.\n```json\n{"text": "가나다"}\n```')
        self.assertEqual(data, {"text": "가나다"})
        self.assertIsNone(quality.validate(data, prompts.TONE_SCHEMA))
        self.assertIsNotNone(quality.validate({"txt": "x"}, prompts.TONE_SCHEMA))
        self.assertIsNone(quality.extract_json("JSON 이 없습니다"))

    def test_enum_checked(self):
        schema = prompts.seed_schema()
        bad = {"complaints": [{"text": "t", "requests": [{"type": "아무거나", "target": "a", "detail": "b"}],
                               "facts": [], "deadline": "", "location": ""}]}
        self.assertIn("허용되지 않은 값", quality.validate(bad, schema))


class FakeHF(HFBackend):
    """모델 없이 HFBackend 의 '꺼내기 → 확인 → 다시 생성' 흐름만 시험."""

    def __init__(self, outputs):
        self.batch_size, self.max_retries, self.outputs = 2, 1, outputs

    def _prompt(self, task):
        return task.custom_id

    def _generate(self, prompts_, kind):
        return [self.outputs[p].pop(0) for p in prompts_]


class TestHFRetry(unittest.TestCase):
    def test_retry_then_give_up(self):
        task = lambda cid: LLMTask(cid, "tone", "", "", prompts.TONE_SCHEMA, "low")
        fake = FakeHF({"a": ["망가진 출력", '{"text": "두 번째에 성공"}'], "b": ["{}", '{"txt": 1}']})
        res = {r.custom_id: r for r in fake.run([task("a"), task("b")])}
        self.assertEqual(res["a"].data, {"text": "두 번째에 성공"})
        self.assertIsNone(res["b"].data)
        self.assertTrue(res["b"].error)


if __name__ == "__main__":
    unittest.main()
