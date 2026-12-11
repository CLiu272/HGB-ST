"""Build the combined DLPFC benchmark tables, tests, and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ORDER = [
    "HGB-ST",
    "KMeans",
    "Leiden",
    "UTAG",
    "BANKSY",
    "BayesSpace",
    "SpaGCN",
    "STAGATE",
    "GraphST",
    "MENDER",
    "BASS",
    "DR-SC",
]


def read_if_exists(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument(
        "--hgb-summary",
        type=Path,
        default=Path(
            "reproductions/HGB-ST_GWEP_before_round1_20260809_110100/summary.csv"
        ),
    )
    args = parser.parse_args()
    output = args.benchmark_dir

    python_runs = read_if_exists(output / "python_official_runs.csv")
    frames = [
        read_if_exists(output / "shared_baselines_runs.csv"),
        python_runs,
        read_if_exists(output / "r_official_runs.csv"),
    ]
    frames = [frame for frame in frames if not frame.empty]
    runs = pd.concat(frames, ignore_index=True, sort=False)

    # Native R/mclust replaces the provisional tied-covariance sklearn backend.
    native = read_if_exists(output / "native_mclust_runs.csv")
    if not native.empty:
        native["native_mclust_seconds"] = native["runtime_seconds"]
        original_runtime = python_runs.set_index(["method", "dataset"])["runtime_seconds"]
        native["representation_runtime_seconds"] = [
            original_runtime.get((method, int(dataset)), original_runtime.get((method, str(dataset)), np.nan))
            for method, dataset in zip(native["method"], native["dataset"])
        ]
        # Conservative end-to-end estimate: the original representation/training
        # run plus native mclust. This slightly overcounts the provisional GMM.
        native["runtime_seconds"] = (
            native["representation_runtime_seconds"] + native["native_mclust_seconds"]
        )
        methods = set(native["method"])
        runs = runs[~runs["method"].isin(methods)]
        runs = pd.concat([runs, native], ignore_index=True, sort=False)

    hgb = pd.read_csv(args.hgb_summary)
    hgb = hgb.rename(columns={"dataset": "dataset", "runtime_seconds": "runtime_seconds"})
    hgb["method"] = "HGB-ST"
    hgb["seed"] = 0
    hgb["backend"] = "frozen GWEP-before-round1 paper version"
    hgb["AMI"] = np.nan
    runs = pd.concat([runs, hgb], ignore_index=True, sort=False)
    runs["dataset"] = runs["dataset"].astype(str)
    runs["method"] = pd.Categorical(runs["method"], categories=ORDER, ordered=True)
    runs = runs.sort_values(["method", "dataset"]).reset_index(drop=True)
    runs.to_csv(output / "combined_runs.csv", index=False)

    records = []
    for method, group in runs.groupby("method", observed=True, sort=False):
        record: dict[str, object] = {"method": str(method), "n_slices": len(group)}
        for metric in ("ARI", "NMI", "AMI", "spatial_coherence", "runtime_seconds"):
            values = pd.to_numeric(group.get(metric), errors="coerce")
            record[f"{metric}_mean"] = values.mean()
            record[f"{metric}_std"] = values.std(ddof=1)
            record[f"{metric}_median"] = values.median()
            record[f"{metric}_min"] = values.min()
            record[f"{metric}_max"] = values.max()
        records.append(record)
    summary = pd.DataFrame(records).sort_values("ARI_mean", ascending=False)

    ari_wide = runs.pivot(index="dataset", columns="method", values="ARI")
    ranks = ari_wide.rank(axis=1, ascending=False, method="average")
    summary = summary.merge(
        ranks.mean(axis=0).rename("ARI_average_rank"), left_on="method", right_index=True
    )
    summary["ARI_wins"] = summary["method"].map(
        (ari_wide.eq(ari_wide.max(axis=1), axis=0).sum(axis=0)).to_dict()
    )
    summary.to_csv(output / "combined_summary.csv", index=False)

    paired_records = []
    if "HGB-ST" in ari_wide.columns:
        reference = ari_wide["HGB-ST"]
        for method in ari_wide.columns:
            if method == "HGB-ST":
                continue
            pair = pd.concat([reference, ari_wide[method]], axis=1).dropna()
            pair.columns = ["HGB-ST", "baseline"]
            differences = pair["HGB-ST"] - pair["baseline"]
            try:
                p_value = float(wilcoxon(differences).pvalue)
            except ValueError:
                p_value = np.nan
            paired_records.append(
                {
                    "baseline": str(method),
                    "n_pairs": len(pair),
                    "HGB_minus_baseline_mean_ARI": differences.mean(),
                    "HGB_wins": int((differences > 1e-12).sum()),
                    "ties": int((differences.abs() <= 1e-12).sum()),
                    "HGB_losses": int((differences < -1e-12).sum()),
                    "wilcoxon_two_sided_p": p_value,
                }
            )
    pd.DataFrame(paired_records).to_csv(output / "paired_vs_hgb.csv", index=False)

    colors = ["#D62728" if method == "HGB-ST" else "#4C78A8" for method in summary.method]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    x = np.arange(len(summary))
    axes[0].bar(x, summary["ARI_mean"], yerr=summary["ARI_std"], color=colors, capsize=3)
    axes[1].bar(x, summary["NMI_mean"], yerr=summary["NMI_std"], color=colors, capsize=3)
    for ax, metric in zip(axes, ("ARI", "NMI")):
        ax.set_xticks(x, summary["method"], rotation=55, ha="right")
        ax.set_ylabel(f"Mean {metric}")
        ax.set_ylim(0, max(0.75, float(summary[f"{metric}_mean"].max()) + 0.12))
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "mean_ari_nmi.png", dpi=300)
    plt.close(fig)

    heat = ari_wide.reindex(columns=[m for m in ORDER if m in ari_wide.columns]).T
    fig, ax = plt.subplots(figsize=(14, max(4.5, 0.5 * len(heat))), constrained_layout=True)
    image = ax.imshow(heat.to_numpy(), cmap="viridis", vmin=0, vmax=max(0.7, np.nanmax(heat)))
    ax.set_xticks(np.arange(len(heat.columns)), heat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(heat.index)), heat.index)
    for y in range(heat.shape[0]):
        for x_ in range(heat.shape[1]):
            value = heat.iat[y, x_]
            if np.isfinite(value):
                ax.text(x_, y, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if value < 0.25 or value > 0.58 else "black")
    fig.colorbar(image, ax=ax, label="ARI", shrink=0.85)
    fig.savefig(output / "ari_all_slices_heatmap.png", dpi=300)
    plt.close(fig)

    print(summary[["method", "n_slices", "ARI_mean", "NMI_mean", "ARI_average_rank", "ARI_wins"]].to_string(index=False))


if __name__ == "__main__":
    main()
