import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def main():
    total = 0
    pools = (
        [ROOT / "data" / a for a in sys.argv[1:]]
        if len(sys.argv) > 1
        else sorted((ROOT / "data").glob("twin_pairs_*"))
    )
    for pool in pools:
        src = pool / "depth_m"
        if not src.is_dir():
            continue
        dst = pool / "depth_half"
        dst.mkdir(exist_ok=True)
        n = 0
        for p in sorted(src.glob("*.png")):
            q = dst / p.name
            if q.exists():
                continue
            im = Image.open(p)
            im.resize((im.width // 2, im.height // 2), Image.NEAREST).save(q, optimize=True)
            n += 1
        total += n
        print(f"{pool.name}: {len(list(dst.glob('*.png')))} frames ({n} new)", flush=True)
    print(f"Added {total} frames")


if __name__ == "__main__":
    main()
