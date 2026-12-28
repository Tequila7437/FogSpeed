import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import wP_oq_model as OQ

W = OQ.W
NFAM = ("cltrx", "cltrx4", "cltrxb", "cltrxd", "cltrxe", "cltrxn")
