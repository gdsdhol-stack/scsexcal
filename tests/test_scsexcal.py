"""Unit tests for scsexcal verifying recovery of true 1:1 sex ratio under extreme XIST dropout."""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

import scsexcal


def _make_synthetic_50_50_pbmc(n_cells: int = 8000, seed: int = 42):
    """Simulate a true 50:50 M:F pool with realistic 10x 5' PBMC asymmetric capture."""
    rng = np.random.default_rng(seed)
    true_male = rng.random(n_cells) < 0.50
    arms = rng.choice(["Mock", "PolyIC"], size=n_cells)
    cts = rng.choice(["CD4_Naive_CM_T", "Macrophage_CD68"], size=n_cells, p=[0.5, 0.5])

    # Realistic shallow UMI depth: ~700 in T cells, ~1900 in Macrophages
    tot_umi = np.where(
        cts == "CD4_Naive_CM_T",
        rng.gamma(shape=4.0, scale=180.0, size=n_cells),
        rng.gamma(shape=4.0, scale=480.0, size=n_cells),
    )
    tot_umi = np.maximum(np.rint(tot_umi), 250.0)
    u_k = tot_umi / 1000.0

    # Extreme asymmetric capture mimicking 10x 5' R2-only:
    # ChrY: ~1.2/1k in Male T, ~0.35/1k in Male Mac; ~0.01/1k ambient in Female
    r_y = np.where(
        true_male,
        np.where(cts == "CD4_Naive_CM_T", 1.25, 0.35),
        0.01,
    )
    # XIST: only ~0.045/1k in Female T, ~0.065/1k in Female Mac; ~0.0005/1k ambient in Male
    r_x = np.where(
        ~true_male,
        np.where(cts == "CD4_Naive_CM_T", 0.045, 0.065),
        0.0005,
    )
    # X-escape RPS4X: 1.3x higher in Female T cells
    r_esc = np.where(
        cts == "CD4_Naive_CM_T",
        np.where(~true_male, 6.8, 5.2),
        np.where(~true_male, 1.75, 1.55),
    )

    rps4y1 = rng.poisson(r_y * 0.7 * u_k)
    uty = rng.poisson(r_y * 0.3 * u_k)
    xist = rng.poisson(r_x * u_k)
    rps4x = rng.poisson(r_esc * u_k)
    other = np.maximum(tot_umi - (rps4y1 + uty + xist + rps4x), 10.0)

    X = sp.csr_matrix(np.column_stack([xist, rps4y1, uty, rps4x, other]).astype(np.float32))
    obs = pd.DataFrame(
        {
            "arm": arms,
            "cell_type": cts,
            "total_counts": tot_umi,
            "true_sex": np.where(true_male, "Male", "Female"),
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=["XIST", "RPS4Y1", "UTY", "RPS4X", "GAPDH"])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_estimate_sex_ratio_recovers_50_50_under_xist_dropout():
    adata = _make_synthetic_50_50_pbmc(n_cells=10000, seed=7)
    res = scsexcal.estimate_sex_ratio(
        adata, cell_type_key="cell_type", arm_key="arm", use_escape_genes=True
    )
    # Naive calling should exhibit severe fake Male skew (>80%)
    assert res.naive_called_male_pct > 80.0, f"Expected naive skew >80%, got {res.naive_called_male_pct}"
    # Calibrated EM must recover true 50% within +/-4 percentage points
    assert 46.0 <= res.overall_est_male_pct_poisson <= 54.0, (
        f"Expected Poisson EM near 50%, got {res.overall_est_male_pct_poisson}"
    )
    assert 46.0 <= res.overall_est_male_pct_nb <= 54.0, (
        f"Expected NB EM near 50%, got {res.overall_est_male_pct_nb}"
    )


def test_make_balanced_sex_subsets_enforces_exact_1_to_1_and_umi_match():
    adata = _make_synthetic_50_50_pbmc(n_cells=8000, seed=13)
    res = scsexcal.call_sex_calibrated(
        adata, cell_type_key="cell_type", arm_key="arm", prior_male=0.5, posterior_threshold=0.75
    )
    sel_idx, audit = scsexcal.make_balanced_sex_subsets(res.cell_df)
    assert len(sel_idx) > 400
    assert np.allclose(audit["matched_male_pct"].to_numpy(), 50.0)
    assert (audit["umi_ratio_F_over_M"] >= 0.85).all() and (audit["umi_ratio_F_over_M"] <= 1.15).all()


def test_assign_sex_from_donor_clusters_pseudobulk_100pct_accuracy():
    adata = _make_synthetic_50_50_pbmc(n_cells=6000, seed=21)
    # Assign 3 male donors & 3 female donors deterministically from true_sex
    rng = np.random.default_rng(21)
    is_m = adata.obs["true_sex"].values == "Male"
    donors = np.where(
        is_m,
        rng.choice(["donor_0", "donor_1", "donor_2"], size=adata.n_obs),
        rng.choice(["donor_3", "donor_4", "donor_5"], size=adata.n_obs),
    )
    adata.obs["donor_id"] = donors
    df = scsexcal.assign_sex_from_donor_clusters(adata, donor_key="donor_id", arm_key="arm")
    # Every single cell in every donor cluster must be called 100% accurately!
    acc = float((adata.obs["donor_sex"].astype(str) == adata.obs["true_sex"].astype(str)).mean())
    assert acc == 1.0, f"Expected 100% pseudobulk donor sex accuracy, got {acc}"
    assert set(df["assigned_sex"].unique()) == {"Male", "Female"}
