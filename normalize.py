"""Text clean-up applied BEFORE scoring, to undo simple disguises.

It removes invisible characters, maps look-alike letters from other alphabets
back to Latin, rejoins spaced-out letters (K Y C -> KYC) and reverses simple
digit swaps (exp1res -> expires). The saved model is NOT retrained: this only
changes the text it is shown. Ordinary text is left unchanged.
"""
import re
import unicodedata

_PAIRS = [
    # Cyrillic lower case
    ("\u0430", "a"), ("\u0435", "e"), ("\u043e", "o"), ("\u0440", "p"), ("\u0441", "c"),
    ("\u0443", "y"), ("\u0445", "x"), ("\u0456", "i"), ("\u0455", "s"), ("\u0458", "j"),
    ("\u0501", "d"), ("\u04bb", "h"), ("\u04cf", "l"), ("\u051b", "q"), ("\u051d", "w"),
    # Cyrillic upper case
    ("\u0410", "A"), ("\u0412", "B"), ("\u0415", "E"), ("\u041a", "K"), ("\u041c", "M"),
    ("\u041d", "H"), ("\u041e", "O"), ("\u0420", "P"), ("\u0421", "C"), ("\u0422", "T"),
    ("\u0425", "X"), ("\u0406", "I"), ("\u0405", "S"), ("\u0408", "J"),
    # Greek look-alikes
    ("\u03bf", "o"), ("\u03bd", "v"), ("\u03c1", "p"), ("\u03ba", "k"), ("\u03b9", "i"),
    ("\u0391", "A"), ("\u0392", "B"), ("\u0395", "E"), ("\u0396", "Z"), ("\u0397", "H"),
    ("\u0399", "I"), ("\u039a", "K"), ("\u039c", "M"), ("\u039d", "N"), ("\u039f", "O"),
    ("\u03a1", "P"), ("\u03a4", "T"), ("\u03a5", "Y"), ("\u03a7", "X"),
]
CONFUSABLES = dict(_PAIRS)

_ZW_CHARS = "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad"
# Only strip invisible characters that touch a Latin letter, so Indic scripts are untouched.
_ZW = re.compile(f"(?<=[A-Za-z])[{_ZW_CHARS}]+|[{_ZW_CHARS}]+(?=[A-Za-z])")
_TOKEN = re.compile(r"\S+")
_SPACED = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][ \-]){2,}[A-Za-z](?![A-Za-z0-9])")
_DIGITS = re.compile(r"(?<=[A-Za-z])([01])(?=[A-Za-z])")


def _fix_token(tok):
    if not any(ch in CONFUSABLES for ch in tok):
        return tok
    letters = [ch for ch in tok if ch.isalpha()]
    has_latin = any(ch.isascii() for ch in letters)
    if has_latin or all(ch in CONFUSABLES for ch in letters):
        return "".join(CONFUSABLES.get(ch, ch) for ch in tok)
    return tok


def normalize_text(text):
    t = unicodedata.normalize("NFKC", str(text))
    t = _ZW.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = _TOKEN.sub(lambda m: _fix_token(m.group(0)), t)
    t = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t)
    t = _DIGITS.sub(lambda m: {"0": "o", "1": "i"}[m.group(1)], t)
    return t.strip()


def obfuscation_signs(text):
    """Plain-English list of disguises found in the ORIGINAL text."""
    t = unicodedata.normalize("NFKC", str(text))
    signs = []
    if _ZW.search(t):
        signs.append("invisible characters hidden inside words")
    if any(_fix_token(tok) != tok for tok in _TOKEN.findall(t)):
        signs.append("look-alike letters from another alphabet")
    if _SPACED.search(t):
        signs.append("letters spaced out to hide words")
    if _DIGITS.search(t):
        signs.append("digits used in place of letters")
    return signs