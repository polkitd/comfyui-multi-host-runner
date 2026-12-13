#!/usr/bin/env python3
"""Standard verification crops for a generated still.

Usage: python3 prep_crops.py <image> [--persons 2]

Writes next to the image:
  <stem>_crop_lower.png   bottom 42% of the frame, 2x upscale
  <stem>_crop_waist.png   28%-62% height band, 2x upscale
  <stem>_crop_left.png / <stem>_crop_right.png   (only with --persons 2)
                          left/right halves with 10% overlap, 1.5x upscale
Prints one JSON line: {image, size:[w,h], crops:[paths]}.
"""
import json, os, sys
from PIL import Image

def main():
    path = sys.argv[1]
    persons = 2 if "--persons" in sys.argv and sys.argv[sys.argv.index("--persons") + 1] == "2" else 1
    im = Image.open(path).convert("RGB")
    w, h = im.size
    stem = os.path.splitext(path)[0]
    crops = []

    def save(name, box, scale):
        c = im.crop(box)
        c = c.resize((round(c.width * scale), round(c.height * scale)), Image.LANCZOS)
        out = f"{stem}_crop_{name}.png"
        c.save(out)
        crops.append(out)

    save("lower", (0, round(h * 0.58), w, h), 2.0)
    save("waist", (0, round(h * 0.28), w, round(h * 0.62)), 2.0)
    if persons == 2:
        mid = w // 2
        ov = round(w * 0.10)
        save("left", (0, 0, mid + ov, h), 1.5)
        save("right", (mid - ov, 0, w, h), 1.5)
    print(json.dumps({"image": path, "size": [w, h], "crops": crops}))

if __name__ == "__main__":
    main()
