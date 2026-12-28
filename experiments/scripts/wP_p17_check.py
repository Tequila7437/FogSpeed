import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster_hugsim/clients"))
sys.path.insert(0, str(ROOT / "cluster_hugsim"))
Q0 = "Can you see a vehicle ahead in our lane? Answer yes or no."
Q2 = "Is there a parked vehicle at the side of the road ahead? Answer yes or no."
