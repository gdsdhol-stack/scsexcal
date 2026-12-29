# `scsexcal` — Calibrated Sex-Ratio Estimation & Demultiplexing for Pooled scRNA-seq

A lightweight, zero-bloat standalone Python micro-package (`numpy`, `scipy`, `pandas` only — completely independent of `immunochronos`) built to fix the **~87–90% fake Male percentage** artifact in pooled 1:1 (Male:Female) droplet scRNA-seq pipelines.

## Why Naive `XIST` vs `ChrY` Calling Breaks on 10x 5' / Shallow scRNA-seq
1. **Extreme Marker Sensitivity Asymmetry (~7–8×):** `XIST` is a nuclear lncRNA captured in only ~4% of droplets (~7–8% of true female cells, and just ~1% of T cells in 10x 5' R2-only PBMCs), whereas a 10-gene ChrY panel containing cytosolic ribosomal `RPS4Y1` detects ~48% of male cells.
2. **Denominator / Conditioning Fallacy:** Dropping ~73% `Undetermined` cells (which are ~65–90% undetected females) and computing `Male / (Male + Female)` mathematically turns a true **50:50** pool into **~87% Male**.
3. **Confounded Downstream Comparisons:** Naive `XIST+` cells have ~2× higher UMI depth and are myeloid-skewed, whereas naive `ChrY+` cells are lymphocyte-skewed.

## Installation
```bash
pip install -e ./scsexcal
```

## Quick Drop-In Pipeline Usage

### Option A — Expression-Only Fix (`.h5` / `.h5ad` without BAMs)
```python
import scsexcal

# 1. Estimate unbiased cohort sex ratio AND compute calibrated per-cell posteriors
res = scsexcal.call_sex_calibrated(
    adata,
    cell_type_key="cell_type",
    arm_key="treatment",
    doublet_score_key="doublet_score",
    singlet_doublet_cutoff=0.08,   # fit rates on clean singlets
    use_escape_genes=True,         # adds 13 ChrX X-inactivation escape genes
    prior_male=0.5,                # or None to estimate freely per arm
    posterior_threshold=0.80,
)
print(res.arm_summary[["arm", "naive_called_male_pct", "est_true_male_pct_poisson", "est_true_male_pct_nb"]])

# 2. Build 1:1 sex-balanced, cell-type- and UMI-matched subsets before DE / ImmunoChronos
matched_idx, audit_df = scsexcal.make_balanced_sex_subsets(res.cell_df)
adata_balanced = adata[matched_idx].copy()
```

### Option B — Gold-Standard Fix (When Cell Ranger BAMs Are Available)
Run `souporcell` (or `cellsnp-lite` + `vireo`) per library with `-k 6` donors (3M + 3F), merge `donor_id` into `adata.obs`, then assign sex on **pseudobulk donor clusters** (100% `XIST` sensitivity, >95% cell recovery):
```python
donor_sex_df = scsexcal.assign_sex_from_donor_clusters(
    adata, donor_key="donor_id", arm_key="treatment"
)
```
