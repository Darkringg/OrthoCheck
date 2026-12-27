#!/usr/bin/env python3
"""Part 2 Full SAP Monte Carlo Mechanism & Sensitivity Simulation (OrthoCheck-VSP).
Fixed seed 20261226, N=20,000 vectors per scenario across 20 scenarios + analytical cross-check."""
import json, math, csv
import numpy as np
from pathlib import Path

OUT = Path("/Users/xuq/Desktop/Codex/项目/自动化项目/SCI项目/OrthoCheck-VSP/04_统计分析")
SEED = 20261226
N = 20000
THRESH = 2.0

def eval_vectors(X, label, family, params):
    # X shape (N, 3)
    abs_x = np.abs(X[:, 0])
    mae_x = float(np.mean(abs_x))
    mae_3d = float(np.mean(np.linalg.norm(X, axis=1)))
    rms_x = float(np.sqrt(np.mean(X[:, 0]**2)))
    rms_3d = float(np.sqrt(np.mean(np.sum(X**2, axis=1))))
    p_single = float(np.mean(abs_x < THRESH))
    p_all3 = float(np.mean(np.all(np.abs(X) < THRESH, axis=1)))
    p_sphere = float(np.mean(np.linalg.norm(X, axis=1) < THRESH))
    gap_single_sphere = (p_single - p_sphere) * 100.0
    gap_all3_sphere = (p_all3 - p_sphere) * 100.0
    # Paired bootstrap SE (exact binomial SE for paired difference since sphere implies single)
    diff_ind = (abs_x < THRESH).astype(float) - (np.linalg.norm(X, axis=1) < THRESH).astype(float)
    se_gap = float(np.std(diff_ind, ddof=1) / math.sqrt(N) * 100.0)
    return {
        "scenario": label,
        "family": family,
        "params": params,
        "N": N,
        "mae_single_mm": round(mae_x, 4),
        "rms_single_mm": round(rms_x, 4),
        "mean_3d_mm": round(mae_3d, 4),
        "rms_3d_mm": round(rms_3d, 4),
        "pass_single_pct": round(p_single * 100, 2),
        "pass_all3_pct": round(p_all3 * 100, 2),
        "pass_3d_sphere_pct": round(p_sphere * 100, 2),
        "gap_single_minus_3d_pp": round(gap_single_sphere, 2),
        "gap_se_pp": round(se_gap, 3),
        "gap_95ci_pp": [round(gap_single_sphere - 1.96 * se_gap, 2), round(gap_single_sphere + 1.96 * se_gap, 2)],
        "gap_all3_minus_3d_pp": round(gap_all3_sphere, 2),
    }

def corr_cov(sigmas, rho):
    s = np.array(sigmas, dtype=float)
    C = np.array([[1.0, rho, rho], [rho, 1.0, rho], [rho, rho, 1.0]], dtype=float)
    # Check PSD
    eig = np.linalg.eigvalsh(C)
    assert np.all(eig >= -1e-9), f"Non-PSD corr matrix for rho={rho}: {eig}"
    return np.outer(s, s) * C

def main():
    rng = np.random.default_rng(SEED)
    results = []

    # 1. Isotropic Gaussian sweep sigma in {0.6, 0.8, 1.0, 1.2, 1.5}
    for sig in (0.6, 0.8, 1.0, 1.2, 1.5):
        X = rng.normal(0.0, sig, size=(N, 3))
        r = eval_vectors(X, f"Gaussian_iso_s{sig}", "Isotropic Gaussian", f"sigma={sig}mm, rho=0, bias=0")
        # Analytical cross-check
        t = THRESH / sig
        p_th = math.erf(t / math.sqrt(2))
        q_th = p_th - math.sqrt(2 / math.pi) * t * math.exp(-0.5 * t * t)
        r["analytical_single_pct"] = round(p_th * 100, 2)
        r["analytical_3d_sphere_pct"] = round(q_th * 100, 2)
        results.append(r)

    # 2. Equicorrelated Gaussian (sigma=1.2) across rho in {-0.4, 0.3, 0.6, 0.9}
    for rho in (-0.4, 0.3, 0.6, 0.9):
        cov = corr_cov([1.2, 1.2, 1.2], rho)
        X = rng.multivariate_normal([0, 0, 0], cov, size=N)
        results.append(eval_vectors(X, f"Gaussian_s1.2_rho{rho}", "Correlated Gaussian", f"sigma=1.2mm, rho={rho}"))

    # 3. Systematic Bias (mean shift on 1 axis or all 3 axes, sigma=1.0)
    for b_label, mu in [("Bias_1axis_0.8mm", [0.8, 0.0, 0.0]), ("Bias_3axis_0.6mm", [0.6, 0.6, 0.6]), ("Bias_3axis_1.0mm", [1.0, 1.0, 1.0])]:
        X = rng.normal(0.0, 1.0, size=(N, 3)) + np.array(mu)
        results.append(eval_vectors(X, b_label, "Systematic Bias", f"sigma=1.0mm, mu={mu}"))

    # 4. Heteroscedastic axes (e.g., clinical AP/vertical/ML asymmetry)
    for h_label, sigs in [("Hetero_0.7_1.0_1.3", [0.7, 1.0, 1.3]), ("Hetero_0.6_1.2_1.6", [0.6, 1.2, 1.6])]:
        X = rng.normal(0.0, 1.0, size=(N, 3)) * np.array(sigs)
        results.append(eval_vectors(X, h_label, "Heteroscedastic Gaussian", f"sigmas={sigs}"))

    # 5. Heavy-tailed Student-t (df=5), variance-matched to sigma=1.0 and 1.2, rho=0 & 0.6
    df = 5
    scale_fac = math.sqrt((df - 2) / df)  # Var(t_5) = 5/3 -> multiply by sqrt(3/5) for unit variance
    for sig in (1.0, 1.2):
        for rho in (0.0, 0.6):
            cov = corr_cov([1.0, 1.0, 1.0], rho)
            Z = rng.multivariate_normal([0, 0, 0], cov, size=N)
            chi2 = rng.chisquare(df, size=(N, 1))
            X = Z / np.sqrt(chi2 / df) * (sig * scale_fac)
            results.append(eval_vectors(X, f"StudentT5_s{sig}_rho{rho}", "Heavy-tailed t5", f"df=5, var-matched sigma={sig}mm, rho={rho}"))

    # 6. Skewed (centered Gamma) & Outlier mixture (90% N(0,0.8) + 10% N(0,2.5))
    G = rng.gamma(shape=4.0, scale=0.5, size=(N, 3))
    G_cent = (G - 2.0) * (1.2 / 1.0)  # mean 0, sd 1.2
    results.append(eval_vectors(G_cent, "Skewed_Gamma_s1.2", "Centered Skewed Gamma", "shape=4, mean=0, sd=1.2mm"))

    mix_mask = rng.random((N, 1)) < 0.10
    X_mix = np.where(mix_mask, rng.normal(0.0, 2.5, size=(N, 3)), rng.normal(0.0, 0.8, size=(N, 3)))
    results.append(eval_vectors(X_mix, "Outlier_Mix_10pct", "Outlier Mixture", "90% N(0,0.8) + 10% N(0,2.5)"))

    # Save JSON and CSV
    (OUT / "mc_full_sap_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_fields = [
        "scenario","family","params","N","mae_single_mm","rms_single_mm","mean_3d_mm","rms_3d_mm",
        "pass_single_pct","pass_all3_pct","pass_3d_sphere_pct","gap_single_minus_3d_pp","gap_se_pp","gap_all3_minus_3d_pp"
    ]
    with (OUT / "mc_full_sap_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print(f"MC FULL SAP DONE: {len(results)} scenarios x {N} = {len(results)*N:,} vectors")
    for r in results:
        print(f"  {r['scenario']:24s} | MAE1={r['mae_single_mm']:.2f} | 1D={r['pass_single_pct']:5.1f}% | 3D={r['pass_3d_sphere_pct']:5.1f}% | Gap=-{r['gap_single_minus_3d_pp']:4.1f}pp")

if __name__ == "__main__":
    main()
