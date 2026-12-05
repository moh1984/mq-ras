"""
Local self-test of the platform kit, using SIMULATED encoder channels (no real
platform needed). It mirrors the real check flow exactly:

  stego image  ->  recompress once with a chosen encoder  ->  save under a random
  name (as a platform would)  ->  run `platform_test.py check` with the matching preset.

Run from the repository folder:
    python platform_selftest.py        (or:  py platform_selftest.py )

Expected: ~100% for the paper set through Pillow; ~0% through mozjpeg's default
encoder (which is WHY the real-platform test matters); ~100% for the
encoder-robust set through mozjpeg's default encoder.
"""
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import channels as CH   # noqa: E402


def simulate(stego_dir, enc, qf, dl_dir, seed=0):
    """Pass every stego through ONE recompression with encoder `enc` at quality `qf`
    and write the resulting JPEG bytes under a randomised name/order."""
    random.seed(seed)
    if os.path.isdir(dl_dir):
        shutil.rmtree(dl_dir)
    os.makedirs(dl_dir)
    files = [f for f in os.listdir(stego_dir) if f.endswith(".jpg")]
    random.shuffle(files)
    for i, f in enumerate(files):
        pixels = CH._decode(open(os.path.join(stego_dir, f), "rb").read())
        data = CH.encode(pixels, enc, qf)
        open(os.path.join(dl_dir, f"IMG_{random.randint(10000, 99999)}_{i}.jpg"), "wb").write(data)
    return len(files)


def run_check(preset, stego_dir, dl_dir):
    env = dict(os.environ, MQRAS_PRESET=preset)
    out = subprocess.run([sys.executable, os.path.join(HERE, "platform_test.py"), "check", stego_dir, dl_dir],
                         capture_output=True, text=True, env=env)
    for line in out.stdout.splitlines():
        if "recovered" in line or "unrecovered" in line:
            print("    " + line)
    if out.returncode != 0 and out.stderr:
        print("    [error]", out.stderr.strip().splitlines()[-1])


def main():
    kit = os.path.join(HERE, "platform_kit")
    if not os.path.isdir(kit):
        sys.exit("platform_kit/ not found next to this script.")
    tmp = tempfile.mkdtemp(prefix="mqras_selftest_")
    scenarios = [
        ("A: paper set via Pillow QF75                 (expect ~100%)", "paper", "stego_paper", "pil", 75),
        ("B: paper set via mozjpeg-default QF75         (expect ~0%: encoder sensitivity)", "paper", "stego_paper", "moz3t", 75),
        ("C: encoder-robust set via mozjpeg-default QF75(expect ~100%: fallback works)", "encoder-robust", "stego_encoder_robust", "moz3t", 75),
    ]
    try:
        for label, preset, folder, enc, qf in scenarios:
            stego = os.path.join(kit, folder)
            dl = os.path.join(tmp, f"{folder}_{enc}{qf}")
            simulate(stego, enc, qf, dl)
            print(label)
            run_check(preset, stego, dl)
            print()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
