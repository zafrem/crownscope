"""Images and videos through the installed package, with real files: needs the `media` extra and ffmpeg.

Run from a directory outside the checkout, after smoke.py. It makes its own pictures and clips, switches the media
signal on in a copy of the blog pack, and checks which documents are reported as sharing media.
"""
import json
import random
import subprocess
import sys
from importlib import resources
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageOps


def picture(seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (320, 240))
    draw = ImageDraw.Draw(img)
    for x in range(0, 320, 32):
        for y in range(0, 240, 32):
            draw.rectangle([x, y, x + 31, y + 31], fill=tuple(rng.randint(0, 255) for _ in range(3)))
    return img


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], cwd="media", check=True)


Path("media").mkdir(exist_ok=True)
original = picture(1)
original.save("media/original.png")
original.resize((160, 120)).save("media/small.jpg", quality=50)
ImageOps.mirror(original).save("media/mirrored.png")
picture(2).save("media/unrelated.png")
for i in range(3, 9):
    picture(i).save(f"media/frame{i}.png")
Path("media/frames.txt").write_text("".join(f"file 'frame{i}.png'\nduration 3\n" for i in range(3, 9)), encoding="utf-8")
ffmpeg("-f", "concat", "-i", "frames.txt", "-vf", "fps=10,format=yuv420p", "clip.mp4")
ffmpeg("-i", "clip.mp4", "-vf", "scale=240:180", "-crf", "30", "clip-again.mp4")

pack = yaml.safe_load(resources.files("crownscope.packs").joinpath("blog.yml").read_text(encoding="utf-8"))
pack["signals"].append("media")
for band in pack["weights"].values():
    band["media"] = 0.3
Path("media-pack.yml").write_text(yaml.safe_dump(pack, allow_unicode=True, sort_keys=False), encoding="utf-8")

files = {"original": "original.png", "small": "small.jpg", "mirrored": "mirrored.png", "unrelated": "unrelated.png",
         "clip": "clip.mp4", "clip-again": "clip-again.mp4"}
Path("media.csv").write_text("id,text,media\n" + "".join(f"{k},후기 {k},{v}\n" for k, v in files.items()),
                             encoding="utf-8")
done = subprocess.run([sys.executable, "-m", "crownscope", "analyze", "media.csv", "--pack", "media-pack.yml",
                       "--cumulative", "--media-root", "media"], capture_output=True)
assert done.returncode == 0, done.stderr.decode("utf-8", "replace")

shared = {}
for row in json.loads(done.stdout.decode("utf-8"))["results"]:
    signal = next(s for s in row["signals"] if s["name"] == "media")
    assert signal["status"] == "ok", (row["id"], signal["reason"])
    shared[row["id"]] = {e["value"] for e in row["evidence"]
                         if e["signal"] == "media" and e["type"] == "similar_document"}
print(shared)
pictures = {"original", "small", "mirrored"}
for name in pictures:
    assert shared[name] == pictures - {name}, name
assert shared["unrelated"] == set()
assert shared["clip"] == {"clip-again"} and shared["clip-again"] == {"clip"}
print("media smoke test passed")
