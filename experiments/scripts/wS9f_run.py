import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wS9e_run as E

D, C, S, B9, HUG = (E.D, E.C, E.S, E.B9, E.HUG)
LIST = {"p09f": ("4944eb9aee99870c", 128), "p09fchk": ("4ce0111f24c51b55", 4)}


def req(d):
    for l in open(d / "client_log.jsonl"):
        c = json.loads(l)
        if c.get("kind") == "request":
            return c


def names(k):
    p = ROOT / f"outputs/w2/p01_lists/{k}.txt"
    h = hashlib.md5(p.read_bytes()).hexdigest()[:16]
    N = ["_".join(l.split()) for l in p.read_text().splitlines() if l.strip()]
    assert h == LIST[k][0] and len(N) == LIST[k][1] == len(set(N)), (k, h, len(N))
    return N
