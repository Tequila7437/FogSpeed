import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor


def main() -> None:
    images_dir = Path(sys.argv[1])
    masks_dir = images_dir.parent / "masks"
    masks_dir.mkdir(exist_ok=True)
    name = "nvidia/segformer-b4-finetuned-cityscapes-1024-1024"
    proc = SegformerImageProcessor.from_pretrained(name)
    model = SegformerForSemanticSegmentation.from_pretrained(name).to("cuda").eval()
    for p in sorted(images_dir.glob("*.jpg")):
        img = Image.open(p).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            logits = model(**inputs).logits
        seg = (
            torch.nn.functional.interpolate(
                logits, size=img.size[::-1], mode="bilinear", align_corners=False
            )
            .argmax(1)[0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )
        Image.fromarray(seg, mode="L").save(masks_dir / p.name, quality=100)
        print(f"{p.name}: classes {sorted(np.unique(seg).tolist())}", flush=True)


if __name__ == "__main__":
    main()
