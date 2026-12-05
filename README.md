# MQ-RAS — Robust Adaptive JPEG Data Hiding for Unknown-Quality Recompression

Reference implementation and experiments for the paper
**“Robust Adaptive JPEG Data Hiding for Social-Network Channels with Unknown
Recompression Quality.”**

> **Scope.** This is **robust data hiding** (robust blind watermarking): the goal
> is reliable, blind recovery of an embedded message after lossy JPEG
> recompression at a quality the sender does not know. **Undetectability is not a
> goal** — a dedicated steganalyzer detects the embedding, which we report
> honestly (see *Results*). The contribution is **robustness**.

---

## Highlights

- **Unknown-quality channel.** The channel recompresses at any quality
  `QF_c ≥ QF_min`; the receiver re-quantises on the `QF_min` grid. A simple
  error-margin analysis `(q_min − q_c)/2` explains why the hardest channels are
  those *just above* `QF_min`.
- **MQ-RAS** combines a robust coefficient set (`q ≥ 12`), syndrome-trellis
  coding with an **exposure cap**, Reed–Solomon + AES-256-GCM, and a
  **multi-quality channel-in-the-loop verification**.
- **Validated on ALASKA2.** On 500 real ALASKA2 images, ≥ **96.4 %** worst-case
  recovery across QF 70–95 without knowing the quality (95 % CI reported).
- **Colour** support (luminance channel), two re-implemented published baselines
  (DMAS/GMAS-style, sign-based), DCTR + SRNet steganalysis. Every table and figure
  regenerates from committed result files (see Reproducibility below).

## Key results (ALASKA2, 1000 images unless noted)

| Metric | MQ-RAS | Standard UERD-STC+RS | DMAS-fixed@70 |
|---|---|---|---|
| Worst-case recovery, QF 70–95 | **96.4 %** (500 img) | collapses to 1.6 % | 29 % (dev) |
| DCTR detection error P_E (64 B) | 0.02 | — | — |

**Detectability is reported transparently:** DCTR detects the embedding on
ALASKA2 (`P_E ≈ 0.02`). The authenticated-encryption and error-correction
overhead means lowering the payload is unlikely to recover undetectability;
`payload_study.py` quantifies this on request, and a full ALASKA2 payload sweep
is left as future work. See the manuscript, Section 6.6.

---

## v2.1 — encoder-shift study and strict verification

The manuscript's channel is Pillow/libjpeg with IJG tables, and the
verification loop uses that same encoder, so the headline numbers at the
verified qualities are close to the verification success rate by construction.
`encoder_experiment.py` tests the method on JPEG encoders that are **not** in the
verification loop (`channels.py`: libjpeg 6b, libjpeg-turbo float DCT, and
mozjpeg 4.0.3 with nine base-table families, with and without trellis
quantisation), on 96 development covers, 64-byte message, QF 70–95.

Worst-case recovery over QF 70–95, verified (sendable) stegos only:

| Channel (held-out unless *) | MQ-RAS (paper) | MQ-RAS-T | MQ-RAS-T6 |
|---|---|---|---|
| IJG tables: Pillow*, libjpeg 6b, turbo float-DCT | 100 | 100 | 100 |
| IJG tables + trellis (mozjpeg) | 13.8 | 100 | 98.1 |
| mozjpeg default (ImageMagick tables + trellis) | 0.0 | 100* | 96.2* |
| PSNR-HVS / Klein tables | 0.0 / 0.0 | 100 / 100 | 100 / 96.2 |
| PSNR-HVS tables + trellis | 0.0 | 86.2 | 64.2 |
| Watson tables (coarser than the envelope) | 0.0 | 0.0 | 0.0 |
| Covers verified (sendable) | 97.9 % | 30.2 % | 55.2 % |
| Coefficient changes / PSNR stego | 342 / 35.9 dB | 526 / 34.6 dB | 557 / 34.0 dB |

* **MQ-RAS-E** (paper grid + mozjpeg added to verification) verifies **0 %** of
  covers: on the IJG QF_min grid, other table families are coarser than the
  cover at the robust positions, so verification alone cannot fix it.
* **MQ-RAS-T** places the cover on the element-wise maximum of the QF_min tables of
  three families (IJG, mozjpeg MS-SSIM, mozjpeg ImageMagick) and verifies with three
  encoders; **MQ-RAS-T6** additionally caps the STC exposure at w ≤ 6.
* The condition that matters is **table dominance** (q_c ≤ q_cover element-wise,
  with round-to-nearest quantisation), not "QF_c ≥ QF_min". Trellis quantisation is
  the hardest channel. Costs: fewer usable covers, ~60 % more changes, ~1.9 dB lower
  PSNR, and a non-standard quantisation table in the sent JPEG (a forensic cue).

**Detectability of MQ-RAS-T6** (`security_encoder.py` -> `security_encoder.json`;
784 development covers, DCTR + FLD ensemble, source-grouped 5-fold CV, 64 B):

| Warden comparison | P_E before upload | P_E after channel (QF 75) |
|---|---|---|
| MQ-RAS (paper): IJG cover vs stego, verified pairs (n=777) | 0.104 | 0.103 |
| MQ-RAS-T6: envelope cover vs stego, verified pairs (n=431) | 0.110 | 0.114 |
| Table cue: IJG cover vs envelope cover, **no message** | **0.000** | **0.001** |

The embedding itself is about as detectable as the paper's (differences are
within the ±0.01 spread across classifier seeds). However, the envelope grid
is detected perfectly, before upload and even after the platform recompresses
at QF 75. Against a warden whose reference images are ordinary JPEGs, MQ-RAS-T6
is therefore fully detectable: it buys robustness to unknown encoders at the
price of undetectability. These numbers come from the development set, so the
absolute P_E values are optimistic (ALASKA2 values are far lower, Sec. 6.6).

```bash
python encoder_experiment.py 96   # -> encoder_robustness.json (~30 min on 2 cores)
python encoder_report.py          # tables + fig_encoder_shift.png
python security_encoder.py       # DCTR detectability (~55 min on 2 cores)
python test_mqras.py              # automated checks
```

**Strict verification.** `embed` now raises `mqrdm_jpeg.CoverUnsuitable` when the
stego does not decode on every verification channel (previously it returned the
image with `verified=False`). Experiment drivers pass `strict=False` so failures
are still counted; with default parameters the stego bytes are identical to v2.0.
Presets: `J.PRESETS["paper"]`, `J.PRESETS["encoder-robust"]` (= MQ-RAS-T6);
`platform_test.py` reads `MQRAS_PRESET`.

---

## v2.4 — Validation on real social-network platforms

The stego images in `platform_kit/` (41 at the paper preset, 20 at the
encoder-robust preset, each carrying a **64-byte** message to match the paper's
main experiments) were uploaded through live platforms, downloaded, and the message
re-extracted blind. `platform_test.py check` matches each downloaded image to its
embedding key by content, so platform renaming/reordering is handled automatically,
and writes a `_check_results.json` log.

| Platform | Mode | Recovered | Recovery | Output quality | Resized |
|---|---|---|---|---|---|
| WhatsApp | photo | 41/41 | **100 %** | ≈ QF 66 | none |
| Facebook | post | 40/41 | **97.6 %** | ≈ QF 88 | none |

Neither platform resized the images, so recovery was near-complete. WhatsApp
recompressed below the `QF_min = 70` floor yet recovered every message, confirming
that the robust-set margin plus Reed–Solomon error correction tolerate a slightly
crossed floor; the single Facebook failure was a dark, low-texture cover. See the
manuscript, Section 6.8. Results: `platform_results.json`; per-image logs:
`platform_kit/down_*/_check_results.json` (added from the authors' run).

`platform_test.py check` writes a per-image + aggregate record to
`<download_folder>/_check_results.json`, so each run is independently verifiable.

Verify the tooling locally (simulated channels, no phone needed):

```bash
python platform_selftest.py    # ~100% via Pillow; 0% via mozjpeg default; 100% for the encoder-robust set
```

---

## Install

```bash
pip install -r requirements.txt     # or: pip install numpy scipy pillow scikit-image scikit-learn reedsolo cryptography jpeglib numba matplotlib
# torch is only needed for SRNet (optional):  pip install torch
```
On Windows use `py` instead of `python`.

**Reproducibility environment.** `requirements.txt` gives *minimum* version
constraints (NumPy ≥ 1.24, SciPy ≥ 1.10, jpeglib ≥ 1.0, numba ≥ 0.57, …) so the
dependencies resolve across platforms; a minimum constraint is **not** a record
of the exact versions used. **`environment_lock.txt`** lists the versions of a
reference Linux/CPU sandbox in which the released scripts were last run
end-to-end — a concrete, known-good reference point, *not* a forensic per-file
record of the original runs (those span several sessions and were not pinned at
the time). Reproduction is statistical, not bit-for-bit: the
data-dependent steps use fixed seeds (`numpy.random.default_rng` with explicit
offsets), but every embedding draws a fresh random salt and nonce, as AES-GCM
requires, so re-running an experiment gives slightly different figures (see
*Independent re-run* below). When regenerating results, install from `requirements.txt` and
record your own `pip freeze`. The JPEG channel simulators in `channels.py` rely
on `jpeglib`'s bundled libjpeg/mozjpeg builds, so recovery numbers for non-Pillow
encoders are tied to those builds.

## Quick start

```python
import numpy as np, mqrdm_jpeg as J
from PIL import Image

cover = np.array(Image.open("photo.jpg").convert("L"))
cover = cover[: cover.shape[0] // 8 * 8, : cover.shape[1] // 8 * 8]

try:
    stego_jpeg, _, info = J.embed(cover, b"secret message", "password")   # JPEG bytes at QF_min = 70
except J.CoverUnsuitable:
    raise SystemExit("cover unsuitable -> pick another cover")             # nothing unverified is released
open("stego.jpg", "wb").write(stego_jpeg)

msg = J.extract(np.array(Image.open("received.jpg").convert("L")), "password")   # None if too damaged
```

Security-tuned (less detectable, lower capacity): `J.JParams(max_freq=6)`.
Colour: `import mqrdm_color as MC; MC.embed(rgb, b"...", "pw")`.

## Reproduce the experiments

```bash
python stc.py                                   # STC self-test
# development-set experiments:
python final_experiments.py robustness
python final_experiments.py security
python comparison.py robustness && python comparison.py security
python security_band.py
python sign_compare.py robustness && python sign_compare.py security
python ci_experiment.py
# large-scale benchmark (point COVER_DIR at a folder of grayscale images, e.g. ALASKA2/BOSSbase).
# With COVER_DIR set, results are written to *_alaska.json, so the committed dev-set
# *_v2.json files are NOT overwritten (use OUT_TAG=name for any other name):
# Both experiments load COVER_LIMIT images. Security evaluates all of them;
# robustness uses one in two (range(0, N, 2)), so loading 1000 evaluates 500
# distinct covers for robustness and 1000 for security (the reported counts).
COVER_DIR=/path/to/alaska COVER_LIMIT=1000 python final_experiments.py robustness   # -> robustness_alaska.json (500 covers)
COVER_DIR=/path/to/alaska COVER_LIMIT=1000 python final_experiments.py security     # -> security_alaska.json  (1000 covers)
# add PER_IMAGE=1 to also write per-cover recovery to robustness_<tag>_perimage.json
# (the aggregate robustness_<tag>.json is unchanged):
PER_IMAGE=1 COVER_DIR=/path/to/alaska COVER_LIMIT=1000 python final_experiments.py robustness
COVER_DIR=/path/to/alaska python payload_study.py                                   # -> payload_study.json (future-work sweep; not used in the paper)
# figures:
python make_figures.py robustness security pipeline comparison tradeoff
```
**Two levels of reproducibility — please read.**

1. *Tables and figures from committed results (verified).* Every computational
   table and figure in the manuscript is regenerated from the JSON result files
   shipped in this repository — all of those files are present, so a reader can
   rebuild every number without running any experiment (figures via
   `make_figures.py`; the `.docx` manuscript-build scripts are released together
   with the manuscript on publication). The one exception is the real-platform table
   (manuscript Table 9), whose numbers are a manually recorded measurement from
   live uploads (`platform_results.json`); `platform_test.py check` writes a
   `_check_results.json` log per run (see `platform_kit/down_*/`) so the
   measurement is independently verifiable.

2. *Result files from raw data (rule-level).* Regenerating the result files
   themselves reproduces every finding but not every digit (a random salt and
   nonce per embedding; see *Independent re-run* below) and depends on inputs
   not redistributed here: the
   ALASKA2 image subset and the pinned environment (`environment_lock.txt`). The
   ALASKA2 selection is fully determined by the loader in `steganalysis.py`:
   files are taken in ascending filename order, `sorted(files)[:COVER_LIMIT]`,
   each centre-resized to 256×256 grayscale and treated as its own source group.
   Both runs load **`COVER_LIMIT=1000`** images on the **ALASKA2 v2 TIFF
   release** (`ALASKA_v2_TIFF_256_COLOR` → converted to grayscale); security
   evaluates all 1000, while robustness evaluates one in two — `range(0, N, 2)`
   in `final_experiments.py:robustness()` — i.e. 500 distinct covers (hence the
   reported 500 / 1000). Given the same release folder and this limit, the
   subset is reproduced exactly; the result figures then agree up to the
   run-to-run variation described below. To record the exact files used, generate a filename +
   SHA-256 manifest from the same deterministic list:

   ```bash
   python - "$COVER_DIR" "${COVER_LIMIT:-0}" <<'PY'
   import os, sys, hashlib
   cdir, lim = sys.argv[1], int(sys.argv[2])
   exts = (".pgm", ".png", ".tif", ".tiff", ".bmp", ".jpg")
   files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(exts))
   files = files[:lim] if lim else files
   for f in files:
       h = hashlib.sha256(open(os.path.join(cdir, f), "rb").read()).hexdigest()
       print(h, f)
   PY
   ```

## Independent re-run

The development-set experiments were re-run from scratch with the released code
(2 CPU cores; robustness about 6 min, security about 32 min) and compared with the
committed results. Every finding was reproduced. The figures differ slightly,
because each embedding draws a fresh random salt and nonce.

| Experiment | Largest deviation | Headline number (committed → re-run) |
|---|---|---|
| Robustness ladder, 392 crops | 2.3 percentage points | MQ-RAS worst case, QF 70–95: 99.2% → 98.0% |
| DCTR security, 784 crops | 0.011 in P_E | MQ-RAS, 64 B: P_E 0.112 → 0.111 |

The re-run outputs are in `verification/`. To repeat the check:

```bash
OUT_TAG=rerun python final_experiments.py robustness   # -> robustness_rerun.json
OUT_TAG=rerun python final_experiments.py security     # -> security_rerun.json
python verification/compare_rerun.py robustness_rerun.json security_rerun.json
```

With no arguments, `compare_rerun.py` compares the committed results with the
re-run stored in `verification/`.

## Repository layout

| File / group | Purpose |
|---|---|
| `mqrdm_jpeg.py` | **MQ-RAS** and **MQ-RAS-S**: the proposed method |
| `mqrdm_color.py` | Colour (luminance-channel) embedding |
| `stc.py`, `dctr.py`, `srnet.py`, `train_srnet.py` | Syndrome-trellis codes, DCTR features, SRNet detector |
| `dmas.py`, `sign_stego.py` | Re-implemented published baselines |
| `mqrdm.py`, `baseline_lsb.py` | Spatial design (Appendix A), LSB baseline |
| `steganalysis.py` | Cover loading (reads `COVER_DIR`), SPAM features |
| `*_experiments.py`, `comparison.py`, `security_band.py`, `sign_compare.py`, `ci_experiment.py`, `payload_study.py` | Experiment drivers → `*.json` |
| `make_figures.py` | Figures |
| `platform_test.py`, `platform_selftest.py` | Real-platform recovery test + local self-test |
| `platform_kit/` | Ready-to-upload stego sets, per-run `_check_results.json` logs + runbook |
| `*.json` | Committed experiment results (source of all tables/figures) |
| `fig_*.png` | Paper figures |
| `requirements.txt`, `environment_lock.txt` | Minimum constraints + exact pinned reproducing environment |
| `verification/` | Independent re-run outputs + comparison script |
| `CITATION.cff`, `LICENSE` | Citation metadata + MIT licence |
| `paper/` | Manuscript (added upon publication) |

## Limitations (see the paper)

- **Not undetectable** — robust data hiding, not steganography.
- Validated on WhatsApp and Facebook (Section 6.8); larger-scale, colour, and more
  platforms (e.g. Instagram) are future work.
- SRNet implemented and verified to run; GPU training left to the user.

## Citation

```bibtex
@article{alkhazaleh2026mqras,
  title   = {Robust Adaptive JPEG Data Hiding for Social-Network Channels with Unknown Recompression Quality},
  author  = {Alkhazaleh, Mohammad and Baklizi, Mahmoud and Alzghoul, Musab and Al Sardy, Loui},
  year    = {2026},
  note    = {Manuscript}
}
```

## Authors

Mohammad Alkhazaleh (Department of Computer Science, Faculty of Information Technology, Isra University) ·
Mahmoud Baklizi (Department of Computer Science, Faculty of Information Technology, University of Petra) ·
Musab Alzghoul (Department of Computer Science, Faculty of Information Technology, Isra University) ·
Loui Al Sardy (FAU Erlangen-Nürnberg).
Corresponding author: `m.alkhazaleh@iu.edu.jo`.

## License

MIT — see [LICENSE](LICENSE).
