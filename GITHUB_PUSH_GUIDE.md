# GitHub Push Guide — `scsexcal` v0.1.0

`scsexcal` is a standalone, lightweight Python package (`numpy`, `scipy`, `pandas` only — completely independent of `immunochronos`) for depth- and cell-type-calibrated sex-ratio estimation, Bayesian sex calling, balanced Male/Female subsetting, and pseudobulk SNP-cluster sex assignment in pooled scRNA-seq.

## What Is Included in the Clean Repository
- `pyproject.toml` — PEP 621 package metadata (`pip install git+https://github.com/<USER>/scsexcal.git`)
- `LICENSE` — MIT License
- `CITATION.cff` — GitHub citation metadata
- `README.md` — Installation & drop-in usage guide
- `.gitignore` — Excludes build caches, `.h5`/`.h5ad`/`.bam`, and archives
- `.github/workflows/ci.yml` — Automated CI testing on Python `3.10`, `3.11`, and `3.12`
- `scsexcal/__init__.py` & `scsexcal/core.py` — Full package implementation
- `tests/test_scsexcal.py` — Unit tests covering synthetic 50:50 pools under extreme `XIST` dropout, balanced subsetting, and pseudobulk donor-cluster sex calling

---

## Option A: Push to a Brand-New Empty GitHub Repository (Recommended)

1. On GitHub, create a new empty repository named **`scsexcal`** (do **not** initialize with README, `.gitignore`, or License — they are already included).
2. Download the `scsexcal/` folder from the Files panel to your machine (or copy the 10 repository files listed above into a clean local `scsexcal/` directory) and run:

```bash
cd scsexcal

git init -b main
git add pyproject.toml LICENSE CITATION.cff README.md .gitignore .github/workflows/ci.yml scsexcal/__init__.py scsexcal/core.py tests/test_scsexcal.py GITHUB_PUSH_GUIDE.md
git commit -m "Release scsexcal v0.1.0: calibrated scRNA-seq sex ratio & demultiplexing"
git tag -a v0.1.0 -m "scsexcal v0.1.0"

git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/scsexcal.git
git push -u origin main --tags
```

> **Note:** Staging files explicitly as shown above keeps your PBMC study artifacts (`results/`, `scripts/`, and `sex_imbalance_root_cause_and_fix_report.md`) out of the public GitHub repository. If you prefer to inspect tests locally before pushing, run `pip install -e ".[dev]" && pytest -q` first.

---

## Option B: Install Directly in Google Colab After Pushing

Once pushed to GitHub, add a single line to Step 0 of your Colab notebook:

```python
!pip install -q "git+https://github.com/<YOUR_GITHUB_USERNAME>/scsexcal.git"
```

Then replace the naive `0.25 log1p` sex calling in Step 1b with `scsexcal.call_sex_calibrated(...)` and `scsexcal.make_balanced_sex_subsets(...)` (or `scsexcal.assign_sex_from_donor_clusters(...)` when using Souporcell/Vireo).
