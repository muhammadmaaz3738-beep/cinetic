"""Word timing, caption breaks and drawing. Runs without the voice model."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from studio import SKILL, example_font

sys.path.insert(0, str(SKILL / "scripts"))
try:
    import kinetic  # noqa: F401  narrate loads it when Captions is first built
    import narrate as na
finally:
    sys.path.pop(0)


def line(text, step=.3):
    return [na.Spoken(w, i * step, i * step + step * .8) for i, w in enumerate(text.split())]


class Alignment(unittest.TestCase):
    def test_merged_small_words_share_their_sound(self):
        spans = [(0, .2), (.2, .5), (.5, 1)]
        got = na.word_times("one of the men".split(), ["wʌn", "ʌv", "ðə", "mɛn"],
                            ["wʌn", "ʌvðə", "mɛn"], spans)
        self.assertEqual([w.text for w in got], ["one", "of", "the", "men"])
        self.assertAlmostEqual(got[1].start, .2)
        self.assertAlmostEqual(got[1].end, got[2].start)
        self.assertAlmostEqual(got[2].end, .5)
        self.assertEqual((got[3].start, got[3].end), (.5, 1))

    def test_numeral_covers_several_groups_and_a_dash_is_silent(self):
        got = na.word_times(["burns", "20%", "—", "now"], ["bɜːnz", "twɛnti pɚsɛnt", "—", "naʊ"],
                            ["bɜːnz", "twɛnti", "pɚsɛnt", "naʊ"], [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertEqual([(w.start, w.end) for w in got], [(0, 1), (1, 3), (3, 3), (3, 4)])


class Grouping(unittest.TestCase):
    def test_breaks_keep_words_order_and_width(self):
        words = line("Every sound, every step, every face is checked against a prediction. Then it rests.")
        got = [" ".join(w.text for w in g) for g in na.group(words)]
        self.assertEqual(" ".join(got), " ".join(w.text for w in words))
        self.assertTrue(all(len(s) <= 42 for s in got))
        self.assertIn("against a prediction.", got)
        self.assertEqual(got[-1], "Then it rests.")

    def test_a_rest_ends_the_caption_and_times_never_overlap(self):
        words = [na.Spoken("wait", 0, .3), na.Spoken("here", 1.2, 1.5), na.Spoken("now", 1.6, 1.8)]
        groups = na.group(words)
        self.assertEqual([len(g) for g in groups], [1, 2])
        spans = na.windows(groups, linger=2)
        self.assertEqual(spans[0], (0, 1.2))
        self.assertIn("00:00:01,200 --> 00:00:02,400\nhere now", na.srt(words))


class Files(unittest.TestCase):
    def test_round_trip_and_protected_take(self):
        with tempfile.TemporaryDirectory() as tmp:
            words = line("Keep this take.")
            na.save(Path(tmp) / "a", np.zeros(24000, "f4"), 24000, words)
            self.assertEqual(na.load(Path(tmp) / "a" / "voice.json"), (words, 1.0))
            with self.assertRaises(FileExistsError):
                na.save(Path(tmp) / "a", np.zeros(24000, "f4"), 24000, words)


class Drawing(unittest.TestCase):
    def test_each_word_arrives_on_its_frame(self):
        import skia as sk

        words = line("Hear every word land on time.", .5)
        for size in ((640, 360), (360, 640)):
            shown = na.Captions(words, example_font(None), fps=30, frame=size)
            for word in words:
                n = int(word.start * 30 + 1e-6)
                before = sum(1 for w in words if int(w.start * 30 + 1e-6) < n)
                current = shown.at(n)
                self.assertEqual(current[-1].ink.text, word.text)
                self.assertLessEqual(len(current), before + 1)
            canvas = sk.Surface(*size)
            canvas.getCanvas().clear(0xFF000000)
            shown.draw(canvas.getCanvas(), 20, 0xFFFFFFFF, accent=0xFFFF0000, shade=0xFF0000FF)
            self.assertGreater(canvas.toarray()[:, :, :3].max(), 200)


if __name__ == "__main__":
    unittest.main()
