import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
EMPTY8 = [
    "scene-0051",
    "scene-0062",
    "scene-0138",
    "scene-0166",
    "scene-0167",
    "scene-0254",
    "scene-0418",
    "scene-0661",
]
HIT411_X = (70.0, 80.0)


def fog_v(tag):
    if tag == "clear":
        return (None, "clear")
    m = re.match("^(S|LF)(\\d+)$", tag)
    return (float(m.group(2)), {"S": "S", "LF": "L"}[m.group(1)])
