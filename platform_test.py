"""
Real-platform test (Roadmap R5) — run on your own computer.

Step 1  make stego images to upload:
    python platform_test.py make  <folder_of_your_photos>  <out_folder>  [password]
    -> out_folder/stego_XXX.jpg  (+ manifest.json with the hidden messages)
Step 2  upload every stego_XXX.jpg to the platform (WhatsApp as photo, Telegram as
        photo, Facebook, Instagram ...), download them back into a folder,
        keeping the file order or names.
Step 3  check extraction:
    python platform_test.py check <out_folder> <downloaded_folder> [password]
    -> prints success per image and the platform's apparent JPEG quality.
Grayscale only (the prototype embeds in luminance of a grayscale JPEG).
"""
import json
import os
import sys

import numpy as np
from PIL import Image

import mqrdm_jpeg as J

# MQRAS_PRESET=paper (default) or encoder-robust; use the SAME preset for make and check
P = J.PRESETS[os.environ.get("MQRAS_PRESET", "paper")]


def make(src, out, pw="research-key"):
    os.makedirs(out, exist_ok=True)
    # Message size in bytes (default 64, matching the paper's main experiments);
    # override with MSG_BYTES. The 3-digit index is placed first so every message
    # stays distinct even if truncated.
    nbytes = int(os.environ.get("MSG_BYTES", "64"))
    files = sorted(f for f in os.listdir(src) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    man = []
    for i, f in enumerate(files):
        im = np.array(Image.open(os.path.join(src, f)).convert("L"))
        h, w = (im.shape[0] // 8) * 8, (im.shape[1] // 8) * 8
        msg = f"{i:03d}:MQ-RAS platform test message ".encode().ljust(nbytes, b".")[:nbytes]
        try:
            st, _, info = J.embed(im[:h, :w], msg, f"{pw}-{i}", P)
        except J.CoverUnsuitable:
            print(f, "NOT verified -> skipped (choose another photo)")
            continue
        name = f"stego_{i:03d}.jpg"
        open(os.path.join(out, name), "wb").write(st)
        man.append(dict(file=name, source=f, message=msg.decode(), verified=info["verified"], nsym=info["nsym"]))
        print(name, "verified")
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)


def _quality(path):
    try:
        q = Image.open(path).quantization[0]
        return round(100 - (np.mean(q) - 1) * 50 / 49) if q else None   # rough estimate only
    except Exception:
        return None


def check(out, down, pw="research-key"):
    """Order- and name-independent: each downloaded image is matched against every
    manifest entry's key, so platforms that rename or reorder files are fine."""
    man = json.load(open(os.path.join(out, "manifest.json")))
    entries = [dict(idx=int(m["file"][6:9]), message=m["message"], shape=np.array(
        Image.open(os.path.join(out, m["file"])).convert("L")).shape, matched=False) for m in man]
    got = sorted(f for f in os.listdir(down) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    resized = 0
    records = []
    for f in got:
        im = np.array(Image.open(os.path.join(down, f)).convert("L"))
        hit = None
        for e in entries:
            if e["matched"]:
                continue
            r = J.extract(im, f"{pw}-{e['idx']}", P)
            if r is not None and r.decode(errors="ignore") == e["message"]:
                hit = e
                break
        size_note = ""
        if hit is not None:
            hit["matched"] = True
        else:
            if all(im.shape != e["shape"] for e in entries):
                resized += 1
                size_note = f" | size {im.shape} differs from every stego -> platform resized/cropped (A3 violated)"
        q = _quality(os.path.join(down, f))
        print(f, "OK" if hit else "FAILED", "| approx. platform quality:", q, size_note)
        records.append(dict(file=f, recovered=bool(hit), stego_idx=(hit["idx"] if hit else None),
                            quality=q, resized=bool(size_note)))
    ok = sum(e["matched"] for e in entries)
    print(f"\n{ok}/{len(entries)} messages recovered ({len(got)} images downloaded"
          + (f", {resized} resized/cropped by the platform" if resized else "") + ")")
    miss = [e["idx"] for e in entries if not e["matched"]]
    if miss:
        print("unrecovered stego indices:", miss)
    # write a verifiable per-image + aggregate record next to the downloaded images
    summary = dict(stego_dir=out, download_dir=down, preset=os.environ.get("MQRAS_PRESET", "paper"),
                   n_stego=len(entries), n_downloaded=len(got), recovered=ok,
                   recovery_pct=(100.0 * ok / len(entries) if entries else 0.0),
                   resized=resized, unrecovered_stego_idx=miss, per_image=records)
    with open(os.path.join(down, "_check_results.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"-> {os.path.join(down, '_check_results.json')}")


if __name__ == "__main__":
    {"make": make, "check": check}[sys.argv[1]](*sys.argv[2:])
