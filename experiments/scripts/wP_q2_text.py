import re

NEG = re.compile(
    "^(no\\b|false\\b)|\\b(not|isn't|is not|isn’t)\\s+(very\\s+|really\\s+|particularly\\s+)?fogg?y?\\b|\\bno (fog|mist|signs? of fog)\\b",
    re.I,
)
POS = re.compile(
    "^(yes\\b|true\\b)|\\b(is|it's|it’s|looks|appears|seems)\\s+(very\\s+|quite\\s+|extremely\\s+|slightly\\s+|a bit\\s+|somewhat\\s+|indeed\\s+)?(fogg?y|mist?y|hazy)\\b|\\b(dense|heavy|thick) fog\\b",
    re.I,
)


def cls(t):
    t = t.replace("<|answer_end|>", "").replace("<|im_end|>", "").strip()
    if NEG.search(t):
        return "no"
    if POS.search(t):
        return "yes"
    return "other"
