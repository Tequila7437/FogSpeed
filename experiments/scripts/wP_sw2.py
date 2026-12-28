import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_sxm2 as S2

W = S2.W
DIRS = S2.NFAM + ("cltrxi",)
