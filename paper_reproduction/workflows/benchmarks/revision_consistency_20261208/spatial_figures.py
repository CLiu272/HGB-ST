"""Revision-only spatial figures tied to the frozen HGB-ST run inventory.

The DLPFC map is redrawn from the later shared-profile prediction.  Other
verified map and boxplot assets are copied byte for byte, preserving their
published orientation, domain colours, baseline panels, and layout.  Neither
the original figure assets nor main.tex is written by this script.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PAPER = ROOT / "HGB-ST Bioinformatics/paper/latex"
OUTPUT = PAPER / "figures/revision_unified_20261208/spatial"
CURRENT = ROOT / "results/simple_hierarchical_fusion_full_benchmark_20260822"
DLPFC = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/final_shared_config"

import fitz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scored_prediction(prediction: Path, reference: Path) -> dict:
    pred = pd.read_csv(prediction, dtype={"spot": str})
    truth = pd.read_csv(reference, dtype={"spot": str})
    if pred.spot.duplicated().any() or truth.spot.duplicated().any():
        raise AssertionError(f"Duplicate spot identifier: {prediction}")
    if set(pred.spot) != set(truth.spot):
        raise AssertionError(f"Prediction/reference spot sets differ: {prediction}")
    truth = truth.set_index("spot").reindex(pred.spot)
    labels = pred.hgb_st_cluster.to_numpy(int)
    return {
        "prediction": relative(prediction),
        "prediction_sha256": sha(prediction),
        "reference": relative(reference),
        "reference_sha256": sha(reference),
        "n_spots": len(pred),
        "predicted_k": int(np.unique(labels).size),
        "clustering_seed": 0,
        "ARI": float(adjusted_rand_score(truth.ground, labels)),
        "NMI": float(normalized_mutual_info_score(truth.ground, labels,
                                                 average_method="arithmetic")),
    }


def canonical_scores() -> dict:
    result = {}
    for section in sorted(p.name for p in DLPFC.iterdir()
                          if p.is_dir() and (p / "spot_clusters.csv").exists()):
        key = f"DLPFC/{section}"
        result[key] = scored_prediction(
            DLPFC / section / "spot_clusters.csv",
            ROOT / f"results/dlpfc_official_benchmark_20260810/predictions/Leiden/{section}.csv",
        )
    for cohort, dataset, reference in [
        ("HBC", "Human_Breast_Cancer", "results/external_official_benchmark_20260811/predictions/Leiden/Human_Breast_Cancer.csv"),
        ("MBA", "Mouse_Brain_Anterior_K52", "results/mouse_brain_anterior_52_20260812/predictions/Leiden/Mouse_Brain_Anterior.csv"),
        ("MOSTA", "MOSTA_E9.5_E1S1", "results/external_official_benchmark_20260811/predictions/Leiden/MOSTA_E9.5_E1S1.csv"),
        ("STARmap", "STARmap_visual_cortex", "results/external_official_benchmark_20260811/predictions/Leiden/STARmap_visual_cortex.csv"),
    ]:
        result[f"{cohort}/{dataset}"] = scored_prediction(
            CURRENT / f"seed0/{cohort}/{dataset}/spot_clusters.csv", ROOT / reference)
    for cohort, sections in [
        ("mPFC", ["BZ5", "BZ9", "BZ14"]),
        ("HPR", [f"MERFISH_0.{s}" for s in ["04", "09", "14", "19", "24"]]),
    ]:
        for section in sections:
            result[f"{cohort}/{section}"] = scored_prediction(
                CURRENT / f"seed0/{cohort}/{section}/spot_clusters.csv",
                ROOT / f"results/stransfer_external_20260816/baselines_seed0/predictions/MENDER/{section}.csv")
    assert len(result) == 24
    return result


def validate_inventory(scores: dict) -> dict:
    path = ROOT / "results/revision_unified_20261208/canonical_runs.json"
    inventory = json.loads(path.read_text(encoding="utf-8"))
    runs = {row["canonical_id"]: row for row in inventory["runs"]}
    assert set(runs) == set(scores)
    for key, score in scores.items():
        run = runs[key]
        assert score["prediction"] == run["prediction_path"]
        assert score["prediction_sha256"] == run["sha256"]["prediction"]
        for metric in ["ARI", "NMI"]:
            assert np.isclose(score[metric], run[metric], atol=1e-12)
    return {"path": relative(path), "sha256": sha(path),
            "matched_runs": len(runs), "all_prediction_hashes_and_scores_match": True}


def pdf_text(path: Path) -> str:
    with fitz.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def copy_asset(source: Path, run_keys: list[str], orientation: str,
               extra: dict | None = None) -> dict:
    target = OUTPUT / source.name
    shutil.copy2(source, target)
    assert sha(source) == sha(target)
    source_png = source.with_suffix(".png")
    if source_png.exists():
        shutil.copy2(source_png, target.with_suffix(".png"))
        assert sha(source_png) == sha(target.with_suffix(".png"))
    return {
        "source_asset": relative(source), "output_asset": relative(target),
        "source_sha256": sha(source), "output_sha256": sha(target),
        "action": "verified_byte_identical_copy", "changed_panel": None,
        "hgb_run_keys": run_keys, "orientation": orientation,
        "categorical_domain_colours_changed": False,
        **(extra or {}),
    }


def assert_scores(table: pd.DataFrame, scores: dict,
                  cohort_column: str | None = None) -> None:
    for row in table.itertuples():
        cohort = str(getattr(row, cohort_column)) if cohort_column else "DLPFC"
        key = f"{cohort}/{row.dataset}"
        expected = scores[key]
        for metric in ["ARI", "NMI"]:
            if not np.isclose(float(getattr(row, metric)), expected[metric], atol=1e-12):
                raise AssertionError(f"{key}/{metric}: source values differ")


def verify_boxplot_geometry(path: Path, panels: list[tuple[str, str, np.ndarray]]) -> list[dict]:
    """Read the plotted HGB-ST boxes from PDF vectors, not just a sidecar CSV."""
    with fitz.open(path) as doc:
        page = doc[0]
        drawings = page.get_drawings()
        words = page.get_text("words")
    red_boxes = sorted([
        d["rect"] for d in drawings if d.get("fill") is not None
        and np.allclose(d["fill"], np.array([232, 93, 100]) / 255, atol=0.005)
    ], key=lambda r: r.x0)
    assert len(red_boxes) == len(panels)
    checks = []
    for box, (cohort, metric, values) in zip(red_boxes, panels):
        x_center = (box.x0 + box.x1) / 2
        grid = [d["rect"] for d in drawings
                if d.get("color") is not None
                and np.allclose(d["color"], np.array([200, 200, 200]) / 255, atol=0.005)
                and d["rect"].width > 100 and d["rect"].height < 0.001
                and d["rect"].x0 < x_center < d["rect"].x1]
        grid_y = sorted(set(r.y0 for r in grid))
        axis_left = grid[0].x0
        tick_pairs = []
        for word in words:
            try:
                value = float(word[4])
            except ValueError:
                continue
            if not axis_left - 65 < word[2] < axis_left:
                continue
            y = (word[1] + word[3]) / 2
            nearest = min(grid_y, key=lambda z: abs(z - y))
            if abs(nearest - y) < 4:
                tick_pairs.append((nearest, value))
        assert len(tick_pairs) >= 3
        slope, intercept = np.polyfit(np.array(tick_pairs)[:, 0],
                                     np.array(tick_pairs)[:, 1], 1)
        median_paths = [d["rect"] for d in drawings
                        if d["rect"].height < 0.001
                        and abs(d["rect"].x0 - box.x0) < 0.1
                        and abs(d["rect"].x1 - box.x1) < 0.1
                        and box.y0 < d["rect"].y0 < box.y1]
        assert len(median_paths) == 1
        observed = np.array([slope * box.y1 + intercept,
                             slope * median_paths[0].y0 + intercept,
                             slope * box.y0 + intercept])
        expected = np.quantile(values, [0.25, 0.5, 0.75])
        assert np.allclose(observed, expected, atol=1e-6), (path, cohort, metric, observed, expected)
        checks.append({"cohort": cohort, "metric": metric,
                       "canonical_q1_median_q3": expected.tolist(),
                       "pdf_vector_q1_median_q3": observed.tolist(),
                       "pdf_box_matches_canonical_source": True})
    return checks


def generate_dlpfc(scores: dict) -> dict:
    from benchmarks.publication_validation_20260814 import prepare_histology_overlay_all_methods as histology
    from benchmarks.prepare_current_dlpfc_spatial_figure import read_current_prediction

    histology._style()
    dataset = histology._load_dlpfc()
    panels, records = histology._load_method_predictions(dataset)
    prediction_path = DLPFC / "151673/spot_clusters.csv"
    prediction = read_current_prediction(prediction_path, np.asarray(dataset.data.obs_names))
    ari = float(adjusted_rand_score(dataset.truth, prediction))
    nmi = float(normalized_mutual_info_score(dataset.truth, prediction,
                                            average_method="arithmetic"))
    assert np.isclose(ari, scores["DLPFC/151673"]["ARI"], atol=1e-12)
    assert np.isclose(nmi, scores["DLPFC/151673"]["NMI"], atol=1e-12)
    aligned = histology.align_dlpfc(dataset.truth, prediction)
    old_path = CURRENT / "seed0/DLPFC/151673/spot_clusters.csv"
    old_prediction = read_current_prediction(old_path, np.asarray(dataset.data.obs_names))
    old_aligned = histology.align_dlpfc(dataset.truth, old_prediction)
    changed_spots = int(np.count_nonzero(old_aligned != aligned))
    baseline_before = {r["method"]: sha(ROOT / r["prediction_file"])
                       for r in records if r["method"] != "HGB-ST"}
    new_panels = [("Reference annotation", dataset.truth, None)]
    for method, labels, score in panels:
        new_panels.append((method, aligned if method == "HGB-ST" else labels,
                           ari if method == "HGB-ST" else score))
    assert len(new_panels) == 12
    cmap, norm = histology._palette(dataset.n_classes)
    figure = plt.figure(figsize=(19.4, 6.65), constrained_layout=True)
    outer = figure.add_gridspec(1, 2, width_ratios=[12.0, 1.70])
    panel_grid = outer[0, 0].subgridspec(2, 12)
    axes = [figure.add_subplot(panel_grid[i // 6, 2 * (i % 6):2 * (i % 6) + 2])
            for i in range(12)]
    legend_axis = figure.add_subplot(outer[0, 1])
    limits = []
    for axis, (method, labels, score) in zip(axes, new_panels):
        histology._plot_overlay(axis, dataset, labels, cmap, norm, point_scale=0.54)
        axis.set_title(method if score is None else f"{method}\nARI={score:.3f}",
                       fontsize=13.3, pad=3.0,
                       color="#0000ff" if method == "HGB-ST" else "black")
        limits.append({"method": method, "xlim": list(axis.get_xlim()),
                       "ylim": list(axis.get_ylim())})
        assert axis.get_ylim()[0] > axis.get_ylim()[1]
    histology._add_legend(legend_axis, dataset, cmap)
    figure.suptitle(dataset.title, fontsize=20.0)
    target = OUTPUT / "dlpfc_151673_histology_all_methods.pdf"
    figure.savefig(target, dpi=250, bbox_inches="tight")
    figure.savefig(target.with_suffix(".png"), dpi=350, bbox_inches="tight")
    plt.close(figure)
    for method, digest in baseline_before.items():
        row = next(r for r in records if r["method"] == method)
        assert sha(ROOT / row["prediction_file"]) == digest
    text = pdf_text(target)
    assert f"ARI={ari:.3f}" in text
    with fitz.open(target) as doc:
        blue = [span["text"] for block in doc[0].get_text("dict")["blocks"]
                for line in block.get("lines", []) for span in line["spans"]
                if span["color"] == 255]
        assert "HGB-ST" in blue and f"ARI={ari:.3f}" in blue
    original = PAPER / "figures/spatial_comparisons" / target.name
    return {
        "source_asset": relative(original), "output_asset": relative(target),
        "source_sha256": sha(original), "output_sha256": sha(target),
        "action": "redrawn_from_authoritative_prediction",
        "changed_panel": "HGB-ST", "changed_spots_after_colour_alignment": changed_spots,
        "hgb_run_keys": ["DLPFC/151673"], "ARI": ari, "NMI": nmi,
        "previous_displayed_ARI": 0.617,
        "title_and_score_colour": "#0000ff",
        "categorical_domain_colours_changed": False,
        "orientation": "original image coordinates: imshow origin=upper; descending y limits; no transpose/rotation/x flip",
        "axes_limits": limits, "baseline_prediction_sha256": baseline_before,
        "layout": "original 2x6 maps with right-side legend; original fonts, colours and point settings",
    }


def verify_rendered_change() -> None:
    """Check independent Poppler renders after generating the revision PDF."""
    from PIL import Image
    qa = OUTPUT / "qa"
    before_png, after_png = qa / "dlpfc_before.png", qa / "dlpfc_after.png"
    before = np.asarray(Image.open(before_png).convert("RGB"))
    after = np.asarray(Image.open(after_png).convert("RGB"))
    assert before.shape == after.shape
    changed = np.any(before != after, axis=2)
    original = PAPER / "figures/spatial_comparisons/dlpfc_151673_histology_all_methods.pdf"
    with fitz.open(original) as doc:
        page = doc[0]
        title = page.search_for("HGB-ST")[0]
        center = (title.x0 + title.x1) / 2
        candidates = [rect for item in page.get_images(full=True)
                      for rect in page.get_image_rects(item[0])
                      if rect.x0 < center < rect.x1 and rect.y0 < page.rect.height / 3]
        panel = max(candidates, key=lambda r: r.width * r.height)
        allowed = panel | title
        scale_x = before.shape[1] / page.rect.width
        scale_y = before.shape[0] / page.rect.height
        x0, y0 = int(np.floor(allowed.x0 * scale_x)) - 2, int(np.floor(allowed.y0 * scale_y)) - 2
        x1, y1 = int(np.ceil(allowed.x1 * scale_x)) + 2, int(np.ceil(allowed.y1 * scale_y)) + 2
    outside = changed.copy()
    outside[y0:y1, x0:x1] = False
    assert int(outside.sum()) == 0
    ys, xs = np.nonzero(changed)
    path = OUTPUT / "spatial_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["dlpfc_poppler_render_validation"] = {
        "before_png": relative(before_png), "after_png": relative(after_png),
        "image_shape": list(before.shape), "changed_pixels": int(changed.sum()),
        "changed_pixel_bbox": [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)],
        "changed_pixels_outside_hgb_panel_and_title": int(outside.sum()),
        "baseline_panels_legend_orientation_and_layout_pixel_identical": True,
    }
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest["dlpfc_poppler_render_validation"], indent=2))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    original_files = [PAPER / "main.tex", *[
        PAPER / p for p in [
            "figures/spatial_comparisons/dlpfc_151673_histology_all_methods.pdf",
            "figures/spatial_comparisons/hbc_histology_all_methods.pdf",
            "figures/spatial_comparisons/mouse_brain_anterior_histology_all_methods.pdf",
            "figures/spatial_comparisons/mosta_e95_e1s1_spatial_comparison_portrait.pdf",
            "figures/spatial_comparisons/starmap_visual_cortex_spatial_comparison.pdf",
            "figures/external_validation/mpfc_all_sections_spatial_comparison.pdf",
            "figures/external_validation/hpr_all_sections_spatial_comparison.pdf",
            "figures/dlpfc/dlpfc_12_slice_ari_nmi_boxplots.pdf",
            "figures/external_validation/lowplex_multisection_ari_nmi_boxplots.pdf",
        ]]]
    before = {relative(p): sha(p) for p in original_files}
    scores = canonical_scores()
    inventory_validation = validate_inventory(scores)
    assets = [generate_dlpfc(scores)]
    spatial = PAPER / "figures/spatial_comparisons"
    for name, key, orientation in [
        ("hbc_histology_all_methods.pdf", "HBC/Human_Breast_Cancer", "original histology image coordinates; descending y; no transforms"),
        ("mouse_brain_anterior_histology_all_methods.pdf", "MBA/Mouse_Brain_Anterior_K52", "original histology image coordinates; descending y; no transforms"),
        ("mosta_e95_e1s1_spatial_comparison_portrait.pdf", "MOSTA/MOSTA_E9.5_E1S1", "original invert_yaxis; original 3x4 PDF panel rearrangement; maps not rotated"),
        ("starmap_visual_cortex_spatial_comparison.pdf", "STARmap/STARmap_visual_cortex", "original invert_yaxis; no transpose/rotation/x flip"),
    ]:
        original = spatial / name
        assert f"ARI={scores[key]['ARI']:.3f}" in pdf_text(original)
        assets.append(copy_asset(original, [key], orientation,
                                 {"recomputed_ARI": scores[key]["ARI"], "recomputed_NMI": scores[key]["NMI"]}))
    low_manifest = ROOT / "results/lowplex_extended_visualization_20260824/all_sections_manifest.csv"
    panel_values = pd.read_csv(low_manifest)
    hgb_values = panel_values.loc[panel_values.method.eq("HGB-ST")]
    assert_scores(hgb_values, scores, "cohort")
    for cohort, name in [("mPFC", "mpfc_all_sections_spatial_comparison.pdf"),
                         ("HPR", "hpr_all_sections_spatial_comparison.pdf")]:
        keys = [k for k in scores if k.startswith(cohort + "/")]
        assets.append(copy_asset(PAPER / "figures/external_validation" / name, keys,
                                 "original raw x/y coordinate convention; no invert_yaxis in source; no transforms",
                                 {"prediction_manifest": relative(low_manifest),
                                  "prediction_manifest_sha256": sha(low_manifest)}))
    dlpfc_values_path = DLPFC / "dlpfc_boxplot_source_values.csv"
    dlpfc_values = pd.read_csv(dlpfc_values_path, dtype={"dataset": str})
    assert_scores(dlpfc_values.loc[dlpfc_values.method.eq("HGB-ST")], scores)
    low_values_path = CURRENT / "lowplex_boxplot_source_values.csv"
    low_values = pd.read_csv(low_values_path)
    assert_scores(low_values.loc[low_values.method.eq("HGB-ST")], scores, "cohort")
    dlpfc_panels = [("DLPFC", metric, dlpfc_values.loc[dlpfc_values.method.eq("HGB-ST"), metric].to_numpy())
                    for metric in ["NMI", "ARI"]]
    low_panels = [(cohort, metric, low_values.loc[low_values.method.eq("HGB-ST") & low_values.cohort.eq(cohort), metric].to_numpy())
                  for cohort in ["mPFC", "HPR"] for metric in ["NMI", "ARI"]]
    for original, values_path, keys, unit in [
        (PAPER / "figures/dlpfc/dlpfc_12_slice_ari_nmi_boxplots.pdf", dlpfc_values_path,
         [k for k in scores if k.startswith("DLPFC/")], "one seed-0 score per section; 12 DLPFC sections"),
        (PAPER / "figures/external_validation/lowplex_multisection_ari_nmi_boxplots.pdf", low_values_path,
         [k for k in scores if k.startswith(("mPFC/", "HPR/"))], "one seed-0 score per section; 3 mPFC or 5 HPR sections"),
    ]:
        shutil.copy2(values_path, OUTPUT / values_path.name)
        geometry = verify_boxplot_geometry(original, dlpfc_panels if "dlpfc" in original.name else low_panels)
        assets.append(copy_asset(original, keys, "unchanged original boxplot layout",
                                 {"source_values": relative(values_path), "source_values_sha256": sha(values_path),
                                  "observational_unit": unit, "restyled": False,
                                  "actual_pdf_vector_validation": geometry}))
    after = {relative(p): sha(p) for p in original_files}
    assert before == after
    result = {
        "protocol": "frozen dataset/cohort profiles; direct means; expression-only clustering; closed-form fusion lambda=0.025; seed0 representative maps",
        "dlpfc_override": "later final_shared_config with 40 PCs and two preprocessing diffusion steps",
        "source_inventory": "results/revision_unified_20261208/canonical_runs.json",
        "source_inventory_validation": inventory_validation,
        "scores_recomputed_by_unique_spot_id": scores,
        "assets": assets,
        "original_main_and_figure_files_unchanged": True,
        "original_file_sha256": before,
        "no_experiments_rerun": True,
        "note": "Main-table repeated-seed means and representative seed0 map scores are different summaries of the same frozen configuration.",
    }
    (OUTPUT / "spatial_manifest.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": relative(OUTPUT), "assets": len(assets),
                      "dlpfc_ARI": scores["DLPFC/151673"]["ARI"],
                      "changed_spots": assets[0]["changed_spots_after_colour_alignment"],
                      "originals_unchanged": before == after}, indent=2))


if __name__ == "__main__":
    if "--verify-renders" in sys.argv:
        verify_rendered_change()
    else:
        main()
