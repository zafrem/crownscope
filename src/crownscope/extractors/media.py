"""`media` signal (SRS FR-9.x): images and videos attached to a document that other documents in the window also use.

The caller attaches media to a document as `meta["media"]`, a list of items. An item is a file path (the kind is
read from the extension), `{"path": ..., "kind": "image" | "video"}`, or `{"kind": ..., "hashes": ["<16 hex>", ...]}`
when the caller has already fingerprinted the file. Nothing is downloaded and the media is never stored: only 64-bit
fingerprints are kept.

An image is fingerprinted with a 64-bit difference hash (dHash), a video with the dHash of key frames (ffmpeg): the
first frame, each scene cut, and a frame at least every `interval_seconds`. With `mirror`, a left-right mirrored copy
matches too. Two images are the same when their hashes differ in at most `max_distance` bits; two videos when
they share at least `min_shared_frames` such frames. The score rises with the number of other documents in the window
that reuse any of this document's media.

Limits: dHash survives re-encoding, resizing and light colour changes; it does not survive crops or rotations.
A trimmed copy of a video with no cuts is matched only through the fixed-interval frames, which may not line up. Legitimate reuse (stock photos, a
brand logo) looks like bulk reuse: list known logos and watermarks in `lists.media_ignore` and raise `min_side`.

Pack inputs, options.media:
  min_side, min_bits, max_distance, mirror, max_items, video{interval_seconds, scene_threshold, max_frames,
  min_shared_frames, timeout_seconds, ffmpeg}, matches{lo, hi}, max_confidence, reference_store_size, evidence_cap
Pack inputs, lists.media_ignore: hex dHashes of media to ignore.
Needs Pillow (extra `media`) to read image files, and ffmpeg on the PATH to read video files.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from ..hashbits import hamming, mirror  # noqa: F401  (re-exported)
from ..result import Evidence, Signal
from . import ramp, register, unavailable

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi"}
HASH_BITS = 64


class MediaError(Exception):
    """One media item could not be fingerprinted; the others still count."""


def hex_hash(h: int) -> str:
    return f"{h:016x}"


def parse_hash(value) -> int:
    try:
        h = int(str(value), 16)
    except ValueError:
        raise MediaError(f"{value!r} is not a hex hash") from None
    if not 0 <= h < 1 << HASH_BITS:
        raise MediaError(f"{value!r} does not fit in {HASH_BITS} bits")
    return h


def _pillow():
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise MediaError("Pillow is not installed (pip install 'crownscope[media]')") from None
    return Image, ImageOps


def dhash(image) -> int:
    """64-bit difference hash: whether each pixel of an 9x8 greyscale thumbnail is brighter than its right neighbour."""
    Image, _ = _pillow()
    resample = getattr(Image, "Resampling", Image).LANCZOS
    px = image.convert("L").resize((9, 8), resample).tobytes()
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (px[row * 9 + col] > px[row * 9 + col + 1])
    return bits


def image_hash(path: str, options: dict) -> int:
    Image, ImageOps = _pillow()
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)  # phones store the rotation in EXIF
            if min(img.size) < options["min_side"]:
                raise MediaError(f"{os.path.basename(path)}: smaller than {options['min_side']}px (icon or spacer)")
            return dhash(img)
    except MediaError:
        raise
    except Exception as e:  # unreadable, truncated or not an image
        raise MediaError(f"{os.path.basename(path)}: {type(e).__name__}") from None


def video_frames(path: str, video: dict) -> list[int]:
    """dHash of up to `max_frames` frames, in order, without repeats.

    With `scene_threshold` > 0 the frames are the first one, every frame where the picture changes by more than the
    threshold (a cut), and a frame whenever `interval_seconds` pass without either. Cuts are in the content, so a copy
    that starts at another moment still picks the same frames after its first cut. With 0, a frame every interval,
    which a trimmed copy rarely lines up with.
    """
    Image, _ = _pillow()
    gap, threshold = video["interval_seconds"], video["scene_threshold"]
    pick = (f"select='gt(scene,{threshold})+isnan(prev_selected_t)+gte(t-prev_selected_t,{gap})'"
            if threshold > 0 else f"fps=1/{gap}")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "f%04d.png")
        # Without passthrough timing ffmpeg repeats each selected frame to fill the gap to the next one.
        timing = [["-fps_mode", "passthrough"], ["-vsync", "0"]] if threshold > 0 else [[]]  # -vsync: before 5.1
        for attempt, flags in enumerate(timing):
            cmd = [video["ffmpeg"], "-v", "error", "-i", path, "-vf", pick, *flags, "-frames:v",
                   str(video["max_frames"]), out]
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=video["timeout_seconds"])
                break
            except subprocess.TimeoutExpired:
                raise MediaError(f"{os.path.basename(path)}: ffmpeg timed out") from None
            except OSError as e:
                raise MediaError(f"{video['ffmpeg']} not found or not executable ({e.strerror or type(e).__name__})") from None
            except subprocess.CalledProcessError as e:
                if attempt + 1 < len(timing) and b"Unrecognized option" in e.stderr:
                    continue  # this ffmpeg does not know the flag; try the older one
                raise MediaError(f"{os.path.basename(path)}: ffmpeg could not read it") from None
        hashes: list[int] = []
        for frame in sorted(Path(tmp).glob("f*.png")):
            with Image.open(frame) as img:
                h = dhash(img)
            if h not in hashes:
                hashes.append(h)
        return hashes


def _kind(item: dict) -> str:
    kind = item.get("kind")
    if kind is None and item.get("path"):
        ext = Path(str(item["path"])).suffix.lower()
        kind = "image" if ext in IMAGE_EXTENSIONS else "video" if ext in VIDEO_EXTENSIONS else None
    if kind not in ("image", "video"):
        raise MediaError(f"{item.get('path') or 'item'}: cannot tell whether it is an image or a video")
    return kind


def _fingerprint(item, options: dict) -> tuple[str, tuple[int, ...]]:
    item = {"path": item} if isinstance(item, (str, os.PathLike)) else item
    if not isinstance(item, dict):
        raise MediaError(f"unsupported media item {item!r}")
    kind = _kind(item)
    if "hashes" in item:
        hashes = tuple(dict.fromkeys(parse_hash(h) for h in item["hashes"]))
    elif item.get("path"):
        path = str(item["path"])
        hashes = (image_hash(path, options),) if kind == "image" else tuple(video_frames(path, options["video"]))
    else:
        raise MediaError("a media item needs a path or hashes")
    if kind == "image" and len(hashes) != 1:
        raise MediaError("an image has exactly one hash")
    if not hashes:
        raise MediaError("no frames")
    return kind, hashes


def fingerprint_media(raw, options: dict, lists: dict) -> tuple[tuple, list[str]]:
    """((kind, hashes), ...) for the usable items of `meta["media"]`, and why each of the others was left out."""
    if isinstance(raw, (str, os.PathLike, dict)):
        raw = [raw]
    ignore = [parse_hash(h) for h in lists.get("media_ignore", [])]
    near = options["max_distance"]
    items, skipped = [], []
    for n, item in enumerate(raw or []):
        if len(items) >= options["max_items"]:
            skipped.append(f"more than max_items={options['max_items']}")
            break
        try:
            kind, hashes = _fingerprint(item, options)
        except MediaError as e:
            skipped.append(str(e))
            continue
        hashes = tuple(h for h in hashes
                       if h.bit_count() >= options["min_bits"]  # a flat image has almost no gradient
                       and not any(hamming(h, g) <= near for g in ignore))
        if hashes:
            items.append((kind, hashes))
        else:
            skipped.append(f"item {n + 1}: blank or on the ignore list")
    return tuple(items), skipped


def score_from_count(count: int, media_size: int, options: dict) -> tuple[float, float]:
    """(score, confidence) for a document whose media appear in `count` other documents, `media_size` of the window
    having media at all. With no match, "no reuse" only means something if the window holds media to compare with."""
    m = options["matches"]
    full = options["max_confidence"]
    confidence = full if count else full * min(1.0, media_size / options["reference_store_size"])
    return ramp(count, m["lo"], m["hi"]), confidence


def find_matches(ctx, items: tuple) -> list[tuple[str, int]]:
    """(doc_id, smallest bit distance) of other documents sharing media with `items`, closest first, once per document."""
    return ctx.memo("media_matches", lambda: ctx.store.media_matches(items, exclude=ctx.doc_id))


def get_items(ctx, lists: dict, options: dict) -> tuple[tuple, list[str]]:
    return ctx.memo("media", lambda: fingerprint_media((ctx.meta or {}).get("media"), options, lists))


class _Media:
    name = "media"
    requires_model = False
    min_length = 0
    relational = True

    def run(self, text, lists, options, ctx=None):
        if not options:
            return unavailable(self.name, "pack has no options.media")
        if ctx is None or ctx.store is None:
            return unavailable(self.name, "requires Cumulative Mode (no store)")
        if not (ctx.meta or {}).get("media"):
            return unavailable(self.name, "document has no media")
        items, skipped = get_items(ctx, lists, options)
        if not items:
            return unavailable(self.name, f"no usable media ({skipped[0] if skipped else 'none'})")

        matches = find_matches(ctx, items)
        score, confidence = score_from_count(len(matches), ctx.store.media_size, options)

        evidence = [Evidence(self.name, "number", f"media_items={len(items)}")]
        if skipped:
            evidence.append(Evidence(self.name, "number", f"media_skipped={len(skipped)}"))
        if matches:
            evidence.append(Evidence(self.name, "number", f"media_matches={len(matches)}"))
            evidence += [Evidence(self.name, "similar_document", doc_id)
                         for doc_id, _ in matches[:options["evidence_cap"]]]
            evidence.append(Evidence(self.name, "number", f"min_distance={matches[0][1]}"))
        return Signal(self.name, score=score, confidence=confidence), evidence


register(_Media())
