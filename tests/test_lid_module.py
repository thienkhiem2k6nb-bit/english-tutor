"""Unit tests for lid_module (stdlib unittest; also runs under pytest).

    python -m unittest -v tests/test_lid_module.py      # or: python -m tutor.lid_module --test
"""

import unicodedata
import unittest

from tutor.lid_module import (EN, OTHER, VI, HeuristicScorer, LIDResult, WordLevelLID,
                              evaluate_tags, forward_backward, is_vi_syllable_shaped, tokenize)


def tag_of(res: LIDResult, token: str, nth: int = 0) -> str:
    hits = [t.lang for t in res.tokens if t.token == token]
    return hits[nth]


class TestPaperExample(unittest.TestCase):
    def setUp(self):
        self.lid = WordLevelLID()

    def test_paper_example_isolated_en(self):
        res = self.lid("Tôi muốn book một flight ticket to London")
        self.assertEqual(res.isolated_en, "book flight ticket to London")
        self.assertTrue(res.has_english)
        self.assertEqual(res.tags, [VI, VI, EN, VI, EN, EN, EN, EN])

    def test_probabilities_are_valid(self):
        res = self.lid("Tôi muốn book một flight ticket to London")
        for t in res.tokens:
            self.assertGreaterEqual(t.p_en, 0.0)
            self.assertLessEqual(t.p_en, 1.0)
            self.assertEqual(t.lang == EN, t.p_en >= 0.5)


class TestAmbiguousShortWords(unittest.TestCase):
    def setUp(self):
        self.lid = WordLevelLID()

    def test_to_english_context(self):
        self.assertEqual(tag_of(self.lid("Tôi muốn fly to London"), "to"), EN)

    def test_to_vietnamese_context(self):
        res = self.lid("cái nhà to")
        self.assertEqual(tag_of(res, "to"), VI)
        self.assertFalse(res.has_english)

    def test_an_both_ways(self):
        self.assertEqual(tag_of(self.lid("I want an apple"), "an"), EN)
        self.assertEqual(tag_of(self.lid("Tôi muốn an toàn"), "an"), VI)

    def test_in_both_ways(self):
        self.assertEqual(tag_of(self.lid("I live in Saigon now"), "in"), EN)
        self.assertEqual(tag_of(self.lid("Tôi cần in tài liệu này"), "in"), VI)

    def test_me_and_cho(self):
        self.assertEqual(tag_of(self.lid("Please call me tomorrow"), "me"), EN)
        res = self.lid("Bạn gửi cho mẹ cái này")
        self.assertEqual(tag_of(res, "cho"), VI)

    def test_single_insertion_in_vietnamese(self):
        res = self.lid("Tôi rất thích cái game này")
        self.assertEqual(res.isolated_en, "game")


class TestContractionsAndPunctuation(unittest.TestCase):
    def setUp(self):
        self.lid = WordLevelLID()

    def test_contractions(self):
        res = self.lid("Tôi không like it, I'm tired")
        self.assertEqual(res.isolated_en, "like it, I'm tired")
        self.assertIn("I'm", [t.token for t in res.tokens])
        self.assertEqual(tag_of(res, "I'm"), EN)

    def test_curly_apostrophe(self):
        res = self.lid("Tôi nghĩ I don’t know")
        self.assertEqual(res.isolated_en, "I don’t know")

    def test_hyphenated(self):
        self.assertEqual(self.lid("Đây là một well-known brand").isolated_en, "well-known brand")

    def test_dangling_punctuation_stripped(self):
        self.assertEqual(self.lid("I like it, nhưng mà đắt quá").isolated_en, "I like it")

    def test_numbers_attach_to_english(self):
        self.assertEqual(self.lid("Tôi muốn book 2 tickets").isolated_en, "book 2 tickets")
        self.assertEqual(self.lid("Tôi có 2 con mèo").isolated_en, "")

    def test_tokenizer_keeps_offsets(self):
        text = "I'm fine, thanks!"
        toks = tokenize(text)
        self.assertEqual([t.text for t in toks], ["I'm", "fine", ",", "thanks", "!"])
        for t in toks:
            self.assertEqual(text[t.start:t.end], t.text)


class TestMonolingual(unittest.TestCase):
    def setUp(self):
        self.lid = WordLevelLID()

    def test_pure_vietnamese(self):
        res = self.lid("Hôm nay trời đẹp quá!")
        self.assertEqual(res.isolated_en, "")
        self.assertFalse(res.has_english)
        self.assertTrue(all(t.lang in (VI, OTHER) for t in res.tokens))

    def test_pure_vietnamese_without_diacritics(self):
        res = self.lid("toi muon an com")
        self.assertFalse(res.has_english)

    def test_pure_english(self):
        s = "I don't want to go to the market today."
        res = self.lid(s)
        self.assertEqual(res.isolated_en, s)
        self.assertTrue(all(t.lang in (EN, OTHER) for t in res.tokens))

    def test_empty_input(self):
        res = self.lid("   ")
        self.assertEqual(res.tokens, [])
        self.assertEqual(res.isolated_en, "")
        self.assertFalse(res.has_english)

    def test_decomposed_unicode_input(self):
        nfd = unicodedata.normalize("NFD", "Tôi muốn book một flight ticket to London")
        self.assertEqual(self.lid(nfd).isolated_en, "book flight ticket to London")


class TestComponents(unittest.TestCase):
    def test_phonotactics(self):
        for w in ("toi", "nguyen", "nghieng", "to", "an"):
            self.assertTrue(is_vi_syllable_shaped(w), w)
        for w in ("flight", "book", "London", "tired", "want", "brand"):
            self.assertFalse(is_vi_syllable_shaped(w), w)

    def test_heuristic_sources(self):
        sc = HeuristicScorer()
        self.assertEqual(sc.score("một")[1], "diacritic")
        self.assertEqual(sc.score("don't")[1], "contraction")
        self.assertEqual(sc.score("to")[1], "ambiguous")

    def test_forward_backward_follows_neighbours(self):
        post = forward_backward([0.95, 0.5, 0.95], 0.3)
        self.assertGreater(post[1], 0.5)
        post = forward_backward([0.05, 0.5, 0.05], 0.3)
        self.assertLess(post[1], 0.5)
        self.assertEqual(forward_backward([], 0.3), [])

    def test_confident_token_not_flipped_by_context(self):
        post = forward_backward([0.95, 0.02, 0.95], 0.3)
        self.assertLess(post[1], 0.5)

    def test_backend_blending_and_failure(self):
        class Stub:
            name = "stub"

            def score_words(self, words, text):
                return [0.0 if w == "London" else None for w in words]

        res = WordLevelLID(backend=Stub(), backend_weight=0.5)("Tôi đến London")
        tok = res.tokens[-1]
        self.assertIn("stub", tok.source)
        self.assertAlmostEqual(tok.p_en_raw, 0.5 * 0.95, places=3)

        class Broken:
            name = "broken"

            def score_words(self, words, text):
                raise RuntimeError("boom")

        res = WordLevelLID(backend=Broken())("Tôi muốn book một flight ticket to London")
        self.assertEqual(res.isolated_en, "book flight ticket to London")

    def test_missing_backend_falls_back(self):
        with self.assertLogs("tutor.lid_module", level="WARNING"):
            lid = WordLevelLID.from_config("fasttext", "/nonexistent/lid.176.ftz")
        self.assertIsNone(lid.backend)

    def test_evaluate_tags(self):
        lid = WordLevelLID()
        res = [lid("Tôi muốn book một flight ticket to London")]
        m = evaluate_tags(res, [[VI, VI, EN, VI, EN, EN, EN, EN]])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["en_f1"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
