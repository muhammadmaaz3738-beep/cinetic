"""Speak a script on this machine and keep the time of every word.

Requires NumPy. Speaking also needs kokoro-onnx and onnx. Drawing captions needs the
kinetic.py dependencies. The model predicts each phoneme's length while it
speaks, so the word times come from the take itself and need no transcription.
"""

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

MODEL_HOME = Path.home() / ".cache" / "kokoro"
SOURCE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL, VOICES, TIMED = "kokoro-v1.0.onnx", "voices-v1.0.bin", "kokoro-v1.0.timed.onnx"
SHA256 = {
    MODEL: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    VOICES: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


# The model's own clock runs three 25 ms frames behind the sound. Kokoro's reference
# package makes the same correction, and a separate speech aligner agrees.
LATE = .075


@dataclass(frozen=True)
class Spoken:
    """One word as written, with its start and end in seconds."""

    text: str
    start: float
    end: float


def setup(home=MODEL_HOME):
    """Fetch the voice model once (about 350 MB) and expose its phoneme lengths."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = home / name
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(SOURCE + name, part)
            part.rename(path)
        with path.open("rb") as fp:
            if _digest(fp) != digest:
                raise ValueError(f"{path} is damaged. Delete it and run setup again.")
    if not (home / TIMED).exists():
        _expose_lengths(home / MODEL, home / TIMED)
    return home


def _digest(fp):
    h = hashlib.sha256()
    while block := fp.read(1 << 20):
        h.update(block)
    return h.hexdigest()


def _expose_lengths(source, dest):
    # The published graph computes frames per phoneme as clip(round(x)) and
    # keeps them internal. Name that result so kokoro-onnx can report it.
    import onnx

    model = onnx.load(str(source))
    rounded = {n.output[0] for n in model.graph.node if n.op_type == "Round"}
    found = [n.output[0] for n in model.graph.node if n.op_type == "Clip" and n.input[0] in rounded]
    if len(found) != 1:
        raise ValueError("This model export has a different layout. Use the pinned v1.0 file.")
    kind = onnx.TensorProto.INT64
    model.graph.node.append(onnx.helper.make_node("Cast", found, ["duration"], to=kind))
    model.graph.output.append(onnx.helper.make_tensor_value_info("duration", kind, None))
    part = dest.with_suffix(".part")
    onnx.save(model, str(part))
    part.rename(dest)


def _sounds(phonemes):
    return "".join(c for c in phonemes if c.isalpha())


def _distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def align(alone, chunks):
    """Match written words to spoken groups, in order.

    alone holds each word's phonemes when spoken by itself. chunks are the
    space-separated groups in the sentence. Speech runs small words together
    ("of the") and a numeral becomes several groups. Returns (words, chunks)
    index ranges that cover both sides.
    """
    a, b = [_sounds(s) for s in alone], [_sounds(s) for s in chunks]
    n, m = len(a), len(b)
    if not n or not m:
        raise ValueError("Provide words and their phonemes.")
    best = {(0, 0): (0, None)}
    for i in range(n + 1):
        for j in range(m + 1):
            if (i, j) == (0, 0):
                continue
            options = []
            steps = [(1, k) for k in range(min(j, 16) + 1)]
            steps += [(k, 1) for k in range(2, 5)] + [(0, 1)]
            for di, dj in steps:
                before = best.get((i - di, j - dj))
                if before is None:
                    continue
                cost = _distance("".join(a[i - di:i]), "".join(b[j - dj:j]))
                # Prefer one to one where the sounds do not decide.
                options.append((before[0] + cost + .01 * (di != 1 or dj != 1), (i - di, j - dj)))
            if options:
                best[i, j] = min(options)
    path, at = [], (n, m)
    while at != (0, 0):
        prior = best[at][1]
        path.append((range(prior[0], at[0]), range(prior[1], at[1])))
        at = prior
    return path[::-1]


def word_times(words, alone, chunks, spans):
    """Spread the timed groups over the words. spans are (start, end) per chunk."""
    out = [None] * len(words)
    for written, heard in align(alone, chunks):
        if not written or not heard:
            continue
        start, end = spans[heard[0]][0], spans[heard[-1]][1]
        weights = [len(_sounds(alone[i])) for i in written]
        if not any(weights):
            weights = [1] * len(written)
        edges = start + (end - start) * np.r_[0, np.cumsum(weights)] / sum(weights)
        for k, i in enumerate(written):
            out[i] = Spoken(words[i], float(edges[k]), float(edges[k + 1]))
    # A mark standing alone, such as a dash, is silent. Show it with the word before.
    clock = min(s for s, _ in spans)
    for i, word in enumerate(out):
        if word is None:
            out[i] = Spoken(words[i], clock, clock)
        clock = out[i].end
    return out


class Narrator:
    """A local voice. Load it once and reuse it for every take."""

    def __init__(self, voice="am_michael", *, speed=1.15, lang=None, say=None, home=MODEL_HOME):
        """say maps a written word to a spelling that sounds right, e.g. {"Cinetic": "sinettic"}."""
        home = Path(home)
        if not (home / TIMED).exists():
            raise FileNotFoundError("Run narrate.py setup once to fetch the voice model.")
        from kokoro_onnx import Kokoro

        self.engine = Kokoro(str(home / TIMED), str(home / VOICES))
        if voice not in self.engine.get_voices():
            raise ValueError(f"Unknown voice. Choose from {', '.join(self.engine.get_voices())}")
        # Voice names begin with their language. Only the English ones are checked here.
        self.lang = lang or {"a": "en-us", "b": "en-gb"}.get(voice[0])
        if self.lang is None:
            raise ValueError("Pass the espeak language code for this voice, such as lang='es'.")
        self.voice, self.speed = voice, speed
        self.say = {k.casefold(): v for k, v in (say or {}).items()}

    def _respell(self, word):
        core = re.sub(r"^\W+|\W+$", "", word)
        new = self.say.get(core.casefold()) if core else None
        return word.replace(core, new) if new else word

    def _passage(self, text, sentence, clause):
        words = text.split()
        said = [self._respell(w) for w in words]
        phonemize = self.engine.tokenizer.phonemize
        phonemes = " ".join(phonemize(" ".join(said), self.lang).split())
        chunks = [c for c in phonemes.split() if _sounds(c)]
        if not chunks:
            raise ValueError(f"Nothing to say in {text!r}.")
        audio, rate, timed = self.engine.create_timed(
            phonemes, self.voice, self.speed, is_phonemes=True,
            sentence_pause=sentence, clause_pause=clause)
        # Batch joins drop spaces, so walk the sounds and skip everything else.
        sounds = iter([p for p in timed if p.phoneme.isalpha()])
        spans = []
        for chunk in chunks:
            group = [next(sounds) for _ in _sounds(chunk)]
            spans.append((max(0., group[0].start - LATE), max(0., group[-1].end - LATE)))
        alone = {w: phonemize(w, self.lang) for w in set(said)}
        return audio, rate, word_times(words, [alone[w] for w in said], chunks, spans)

    def speak(self, script, *, sentence=.35, clause=.12, paragraph=.7, lead=.25, tail=1.0):
        """Return mono audio, its rate and the Spoken words. Blank lines separate paragraphs.

        Pauses, the quiet lead and the tail are in seconds.
        """
        passages = [p for p in re.split(r"\n\s*\n", script) if p.strip()]
        if not passages:
            raise ValueError("The script is empty.")
        if min(sentence, clause, paragraph, lead, tail) < 0:
            raise ValueError("Pauses cannot be negative.")
        parts, words, clock, rate = [], [], 0, 24000
        for k, text in enumerate(passages):
            rest = np.zeros(round((paragraph if k else lead) * rate), "f4")
            audio, rate, spoken = self._passage(text, sentence, clause)
            clock += len(rest)
            words += [Spoken(w.text, w.start + clock / rate, w.end + clock / rate) for w in spoken]
            parts += [rest, audio]
            clock += len(audio)
        parts.append(np.zeros(round(tail * rate), "f4"))
        return np.concatenate(parts), rate, words


# English words that belong with what follows. Avoid ending a caption on one.
LEANING = frozenset("a an the about of to in on at by for from with and or but nor so as if than that "
                    "is are was were be been am will would can could should may might must do does "
                    "did has have had not no my your his her its our their this these those very "
                    "how what when where who why which i you he she it we they every".split())


def _halve(line, fits):
    """Divide a phrase that is too long into even captions, at the kindest gap."""
    if len(line) < 2 or fits(" ".join(w.text for w in line)):
        return [line]
    widths = [len(w.text) + 1 for w in line]
    total = sum(widths)

    def cost(i):
        word = line[i - 1].text
        lean = word.casefold() in LEANING
        return abs(2 * sum(widths[:i]) - total) / total + .5 * lean - .2 * (word[-1] in ",;:")

    i = min(range(1, len(line)), key=cost)
    return _halve(line[:i], fits) + _halve(line[i:], fits)


def group(words, fits=lambda text: len(text) <= 42, *, pause=.45, clause=3):
    """Split words into single-line captions. Break at sentences, rests and full lines.

    A comma also ends a caption that has at least clause words. fits decides
    whether a line has room. Captions measures the real lettering instead.
    """
    out, line = [], []
    for i, word in enumerate(words):
        line.append(word)
        end = word.text.rstrip("\"'”’)]")
        last = i + 1 == len(words)
        rest = not last and words[i + 1].start - word.end >= pause
        comma = end.endswith((",", ";", ":")) and len(line) >= clause
        if last or rest or comma or end.endswith((".", "!", "?", "…")):
            out += _halve(line, fits)
            line = []
    return out


def windows(groups, *, linger=.6):
    """Visible (start, end) seconds per caption. Never overlaps the next one."""
    out = []
    for i, line in enumerate(groups):
        end = line[-1].end + linger
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0].start)
        out.append((line[0].start, end))
    return out


def srt(words, **options):
    """Subtitle text for upload next to the finished film."""
    def stamp(t):
        ms = round(t * 1000)
        return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"

    groups = group(words, **options)
    return "".join(
        f"{i}\n{stamp(a)} --> {stamp(b)}\n{' '.join(w.text for w in line)}\n\n"
        for i, (line, (a, b)) in enumerate(zip(groups, windows(groups)), 1))


def save(folder, audio, rate, words):
    """Write voice.wav, voice.json and voice.srt. Never replaces an earlier take."""
    folder = Path(folder)
    paths = [folder / f"voice.{ext}" for ext in ("wav", "json", "srt")]
    for p in paths:
        if p.exists():
            raise FileExistsError(p)
    folder.mkdir(parents=True, exist_ok=True)
    with wave.open(str(paths[0]), "wb") as fp:
        fp.setparams((1, 2, rate, 0, "NONE", ""))
        fp.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    data = {"seconds": len(audio) / rate, "words": [asdict(w) for w in words]}
    paths[1].write_text(json.dumps(data, indent=1, ensure_ascii=False), "utf8")
    paths[2].write_text(srt(words), "utf8")
    return paths


def load(path):
    """Return (words, seconds) from voice.json."""
    data = json.loads(Path(path).read_text("utf8"))
    return [Spoken(**w) for w in data["words"]], data["seconds"]


class Captions:
    """Bring each word in on the frame its voice begins, with kinetic.Phrase.

    Lines are measured in the real face and laid out once. Call draw with the
    frame number, so every exposure of a frame shows the same words.
    """

    def __init__(self, words, font, *, fps=60, frame=(1920, 1080), size=72, center=(.5, .5),
                 margin=.09, axes=None, **grouping):
        import kinetic as kt
        import lettering as lt

        scale = min(frame) / 1080
        room = frame[0] * (1 - 2 * margin)
        settings = lt.check_face(font, axes)

        def fits(text):
            l, _, r, _ = lt.shape(font, text, axes=settings).place(size * scale, 0, 0).ink
            return r - l <= room - 2

        self.fps, self.scale = fps, scale
        self.groups = group(words, fits, **grouping)
        self.lines = []
        for line, (start, end) in zip(self.groups, windows(self.groups)):
            run = kt.title(font, " ".join(w.text for w in line), size=size, frame=frame,
                           center=center, margin=margin, axes=axes)
            onsets = [math.floor(w.start * fps + 1e-6) for w in line]
            self.lines.append((onsets[0], math.floor(end * fps + 1e-6), kt.Phrase(run), onsets))

    def at(self, n, *, half=.045, rise=14):
        """The words in view at frame n. half is in seconds, rise in pixels at 1080."""
        for start, stop, phrase, onsets in self.lines:
            if start <= n < stop:
                return phrase.read(n, onsets, half=half * self.fps, offset=(0, rise * self.scale))
        return ()

    def draw(self, canvas, n, color, *, accent=None, shade=None, half=.045, rise=14):
        """accent tints a word as it is spoken. shade is a soft ARGB backing over footage."""
        words = self.at(n, half=half, rise=rise)
        if shade is not None:
            import skia as sk

            paint = sk.Paint(AntiAlias=True, Color=shade)
            paint.setMaskFilter(sk.MaskFilter.MakeBlur(sk.kNormal_BlurStyle, 9 * self.scale))
            for word in words:
                canvas.save()
                canvas.translate(word.dx, word.dy)
                canvas.drawPath(word.ink.path, paint)
                canvas.restore()
        for word in words:
            word.draw(canvas, color, start_color=accent)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("setup", help="fetch the voice model once")
    s.add_argument("--home", type=Path, default=MODEL_HOME)
    s = sub.add_parser("speak", help="write voice.wav, voice.json and voice.srt")
    s.add_argument("script", type=Path, help="UTF-8 text, blank lines between paragraphs")
    s.add_argument("out", type=Path, help="folder for this take")
    s.add_argument("--voice", default="am_michael")
    s.add_argument("--speed", type=float, default=1.15)
    s.add_argument("--lang", help="espeak language code")
    s.add_argument("--say", action="append", default=[], metavar="WORD=SOUND")
    s.add_argument("--home", type=Path, default=MODEL_HOME)
    a = p.parse_args()
    try:
        if a.action == "setup":
            print(setup(a.home))
            return
        if any("=" not in x for x in a.say):
            raise ValueError("Write --say as WORD=SOUND.")
        voice = Narrator(a.voice, speed=a.speed, lang=a.lang, home=a.home,
                         say=dict(x.split("=", 1) for x in a.say))
        for path in save(a.out, *voice.speak(a.script.read_text("utf8"))):
            print(path)
    except (OSError, ValueError, ImportError) as e:
        sys.exit(f"narrate.py: {e}")


if __name__ == "__main__":
    main()
