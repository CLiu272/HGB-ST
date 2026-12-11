"""Revision-only biology/representation figures tied to canonical frozen runs.

No model inference, original figure replacement, or manuscript editing occurs.
Unchanged verified panels are retained; changed panel titles use pure blue.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "HGB-ST Bioinformatics/paper/latex"
OUT = PAPER / "figures/revision_unified_20261208/biology_representation"
INVENTORY = ROOT / "results/revision_unified_20261208/canonical_runs.json"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", str(OUT / "cache/numba"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/marker_extension_20260905"))

import fitz
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from benchmarks.publication_figure_style import apply_publication_font
import run_marker_extension as marker

BLUE = "#0000ff"
STATE: dict = {}
RUNS: dict = {}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def canonical(cohort: str, dataset: str) -> Path:
    matches = [r for r in RUNS["runs"]
               if r["cohort"] == cohort and r["dataset"] == dataset]
    assert len(matches) == 1, (cohort, dataset, len(matches))
    return ROOT / matches[0]["source_run_dir"]


def proof(run: Path, extra: tuple[str, ...] = ()) -> dict:
    cfg = yaml.safe_load((run / "run_config.yaml").read_text(encoding="utf-8"))
    assert cfg["ball_representation"]["mode"] == "mean"
    assert cfg["hierarchical_consensus"]["enabled"]
    assert cfg["hierarchical_consensus"]["hierarchy_weight"] == 0.025
    assert cfg["clustering"].get("spatial_feature_weight", 0) == 0
    assert cfg["clustering"].get("dec_iterations", 0) == 0
    assert cfg["clustering"].get("potts_iterations", 0) == 0
    return {"run_directory": rel(run), "model": "direct means; closed-form fusion; lambda=0.025",
            "source_files": {name: {"path": rel(run / name), "sha256": digest(run / name)}
                             for name in ("run_config.yaml", "spot_clusters.csv", "metrics.json") + extra}}


def save_state() -> None:
    STATE["canonical_inventory"] = {"path": rel(INVENTORY), "sha256": digest(INVENTORY)}
    STATE["script"] = {"path": rel(Path(__file__)), "sha256": digest(Path(__file__))}
    (OUT / "manifest.json").write_text(json.dumps(STATE, indent=2, ensure_ascii=False), encoding="utf-8")


def register(key: str, item: dict) -> None:
    STATE.setdefault("assets", {})[key] = item
    if "output" in item:
        item["output_sha256"] = digest(ROOT / item["output"])
    save_state()


def preview(path: Path, width: int = 1500) -> None:
    with fitz.open(path) as d:
        d[0].get_pixmap(matrix=fitz.Matrix(width/d[0].rect.width, width/d[0].rect.width),
                       alpha=False).save(path.with_suffix(".png"))


def reuse() -> None:
    # The supplied selection manifest binds all four composites to exact
    # canonical spot predictions and statistics, not merely a model nickname.
    selection_path = ROOT / "results/marker_supplement_selection_20260905/selection_manifest.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    for item in selection:
        run = canonical(item["family"], item["section"])
        prediction = run / "spot_clusters.csv"
        assert digest(prediction) == item["prediction_sha256"]
        statistics = Path(item["source_statistics"])
        assert digest(statistics) == item["source_statistics_sha256"]
        source = PAPER / f"figures/biological_validation/marker_extension/{item['key']}_supplementary_marker_svg.pdf"
        dest = OUT / source.name
        shutil.copy2(source, dest)
        register(item["key"] + "_marker_svg", {
            "status": "verified exact canonical partition; figure bytes unchanged",
            "original_asset": rel(source), "original_asset_sha256": digest(source),
            "output": rel(dest), "changed_labels_blue": [],
            "partition": proof(run), "selection_manifest": rel(selection_path),
            "statistics_sha256": digest(statistics),
            "spatial_genes": item["spatial_genes"], "heatmap_genes": item["heatmap_genes"]})

    run = canonical("DLPFC", "151673")
    source = PAPER / "figures/dlpfc/dlpfc_151673_current_marker_svg.pdf"
    manifest = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/dlpfc_marker_svg_figure_manifest.csv"
    rows = pd.read_csv(manifest)
    assert set(rows.prediction) == {rel(run / "spot_clusters.csv")}
    statistics = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/biological_validation/DLPFC_151673/domain_markers_top200.csv"
    table = pd.read_csv(statistics)
    pred = pd.read_csv(run / "spot_clusters.csv", dtype={"spot": str})
    counts = pred.groupby("hgb_st_cluster").size()
    assert all(counts[int(c)] == int(n) for c,n in table[["cluster", "n_in"]].drop_duplicates().itertuples(index=False, name=None))
    # Independently verify that each displayed marker's mean expression is
    # calculated over this exact partition and the actual supplied expression.
    cfg = yaml.safe_load((run / "run_config.yaml").read_text(encoding="utf-8"))
    with h5py.File(cfg["data"]["path"], "r") as h:
        x = marker.matrix(h["X"]).astype(np.float32)
        genes = marker.index(h["var"])
        obs = marker.index(h["obs"])
    x = x[marker.align(obs, pred.spot.to_numpy())]
    linear = (sparse.diags(1e4 / np.maximum(np.asarray(x.sum(axis=1)).ravel(), 1.0)) @ x).tocsr().astype(np.float32)
    linear.data = np.log1p(linear.data)
    errors = []
    for row in rows.itertuples():
        stat = table[(table.cluster == row.target_cluster) & (table.gene == row.gene)].iloc[0]
        inside = pred.hgb_st_cluster.to_numpy() == row.target_cluster
        values = linear[:, int(np.flatnonzero(genes == row.gene)[0])]
        error = abs(float(values[inside].mean()) - float(stat.mean_in))
        assert error < 2e-5, (row.gene, error)
        errors.append(error)
    dest = OUT / source.name
    shutil.copy2(source, dest)
    register("dlpfc_marker_svg", {
        "status": "verified final_shared_config 40PC/diffusion2; figure bytes unchanged",
        "original_asset": rel(source), "original_asset_sha256": digest(source),
        "output": rel(dest), "changed_labels_blue": [], "partition": proof(run),
        "selection_manifest": rel(manifest), "statistics": rel(statistics),
        "statistics_sha256": digest(statistics), "max_displayed_marker_mean_error": max(errors)})
    register("framework", {
        "status": "schematic retained; no numerical benchmark or inference-result claims",
        "original_asset": "HGB-ST Bioinformatics/paper/latex/framework.jpg",
        "original_asset_sha256": digest(PAPER / "framework.jpg"),
        "authoring_source": "framework.drawio", "changed_labels_blue": [],
        "note": "Illustrative pipeline/downstream examples are not presented as the canonical benchmark maps."})
    print("Verified and copied five exact-partition marker composites; framework retained.", flush=True)


def hbc() -> None:
    started = time.time()
    run = canonical("HBC", "Human_Breast_Cancer")
    cfg = yaml.safe_load((run / "run_config.yaml").read_text(encoding="utf-8"))
    log, linear, genes, obs, xy, truth, labels, provenance = marker.load(
        "HBC", "Human_Breast_Cancer", cfg, run / "spot_clusters.csv")
    annotations = marker.annotation_map(labels, truth)
    svg = marker.moran(log, xy, genes)
    de = marker.de_stats(log, linear, genes, labels, annotations, svg)
    # Fixed selection rule: strongest passing effect-size marker in each
    # numeric domain; retain the first six domains with a qualifying marker.
    ordered = list(annotations.sort_values("cluster").itertuples())
    selected = marker.select_markers(de, ordered, k=1).head(6).copy()
    assert len(selected) == 6 and selected.cluster.nunique() == 6
    selected = selected.merge(annotations, on=["cluster", "annotation"], validate="one_to_one")
    selected.to_csv(OUT / "hbc_selected_marker_domains.csv", index=False)
    svg.to_csv(OUT / "hbc_spatial_gene_statistics.csv", index=False)
    de[de.marker_svg_pass].to_csv(OUT / "hbc_passing_marker_svg_statistics.csv.gz", index=False)
    apply_publication_font()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    panel_scales = []
    plotted = []
    for ax, row in zip(axes.ravel(), selected.itertuples()):
        values = log[:, int(np.flatnonzero(genes == row.gene)[0])].toarray().ravel()
        image = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap="viridis", s=6,
                           linewidths=0, rasterized=True)
        ax.set_title(row.gene, fontstyle="italic", color=BLUE)
        ax.set_aspect("equal")
        ax.invert_yaxis()  # Preserve the existing HBC spatial-gene orientation.
        ax.axis("off")
        cb = fig.colorbar(image, ax=ax, fraction=.030, pad=.02, shrink=.80, aspect=22)
        ticks = np.linspace(float(values.min()), float(values.max()), 3)
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{v:.1f}" for v in ticks])
        cb.ax.tick_params(labelsize=9, length=2, width=.5, pad=2)
        cb.outline.set_linewidth(.5)
        panel_scales.append({"gene": row.gene, "cluster": int(row.cluster),
                             "vmin": float(values.min()), "vmax": float(values.max())})
        plotted.append(values)
    title = "Human Breast Cancer: spatial expression of domain-associated markers"
    fig.suptitle(title, color=BLUE)
    fig.tight_layout()
    dest = OUT / "hbc_spatial_marker_examples.pdf"
    fig.savefig(dest, bbox_inches="tight", dpi=300)
    fig.savefig(dest.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    np.savez_compressed(OUT / "hbc_plotted_expression.npz", expression=np.stack(plotted, axis=1),
                        genes=selected.gene.to_numpy(), obs_names=obs, spatial=xy)
    register("hbc_spatial_marker_examples", {
        "status": "recomputed marker/SVG statistics on canonical 20-domain prediction; six selected domains",
        "original_asset": "HGB-ST Bioinformatics/paper/latex/figures/biological_validation/hbc_spatial_marker_examples.pdf",
        "original_partition_problem": "previous selection used GWEP features_m0025_n05",
        "output": rel(dest), "partition": proof(run), "provenance": provenance,
        "selection_rule": "one effect-size-ranked passing marker per numeric cluster; first six qualifying clusters; unique genes",
        "thresholds": "Welch two-sided; BH over all cluster-gene pairs <.05; log2FC>.25; pct_in>=.1; pct_difference>=.05; Moran I>.1 and gene-wise BH<.05",
        "expression_scaling": "gene-specific raw log1p(10000*count/library) ranges; no spatial expression smoothing or clipping",
        "selected_domains": selected.to_dict(orient="records"), "per_gene_scales": panel_scales,
        "changed_labels_blue": selected.gene.tolist() + [title],
        "elapsed_seconds": time.time() - started,
        "interpretation": "post-hoc localized expression; reference names assigned only after inference; not independent validation"})
    print("HBC selected genes:", selected[["gene", "cluster", "annotation", "majority_reference", "majority_fraction"]].to_dict("records"), flush=True)


def replace_text_blue(page: fitz.Page, original_spans: list, selected_texts: set[str]) -> None:
    chosen = [(direction, span) for direction, span in original_spans if span["text"] in selected_texts]
    # Called only on freshly composed pages whose copied source region excludes
    # these changed labels; no redaction/reprocessing of unchanged panels.
    page.insert_font(fontname="RevisionTimesBold", fontfile="C:/Windows/Fonts/timesbd.ttf")
    for direction, span in chosen:
        page.insert_text(span["origin"], span["text"], fontname="RevisionTimesBold",
                         fontsize=span["size"], color=(0, 0, 1),
                         rotate=90 if direction == (0., -1.) else 0)
    normalize_blue_font(page)


def normalize_blue_font(page: fitz.Page) -> bool:
    changed = False
    for font in page.get_fonts():
        if font[4] != "RevisionTimesBold":
            continue
        kind, value = page.parent.xref_get_key(font[0], "ToUnicode")
        assert kind == "xref"
        xref = int(value.split()[0])
        old = page.parent.xref_stream(xref).decode("ascii")
        new = re.sub(r"(?m)^(<0003>\s+)<00a0>$", r"\g<1><0020>", old)
        new = re.sub(r"(?m)^(<0010>\s+)<00ad>$", r"\g<1><002d>", new)
        if new != old:
            page.parent.update_stream(xref, new.encode("ascii"))
            changed = True
    return changed


def spans(page: fitz.Page) -> list:
    # Avoid decoding raster blocks while reading text: older PyMuPDF versions
    # can cache indexed/soft-mask images differently after dict extraction.
    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
    return [(line["dir"], span) for block in page.get_text("dict", flags=flags)["blocks"] if block["type"] == 0
            for line in block["lines"] for span in line["spans"]]


def copy_region_identity(page: fitz.Page, original: fitz.Document, region: fitz.Rect) -> None:
    """Keep the source page's identity transform and clip in page coordinates.

    Passing a smaller clip as show_pdf_page's source rectangle can introduce
    a rescaling in older PyMuPDF releases. An explicit PDF clip avoids this.
    """
    page.show_pdf_page(page.rect, original, 0, keep_proportion=False)
    stream = page.get_contents()[-1]
    body = page.parent.xref_stream(stream)
    y_bottom = page.rect.height - region.y1
    prefix = f"q {region.x0:.8f} {y_bottom:.8f} {region.width:.8f} {region.height:.8f} re W n\n"
    page.parent.update_stream(stream, prefix.encode("ascii") + body + b"\nQ")


def l1() -> None:
    from benchmarks import plot_multilevel_granular_balls_20260902 as base
    from benchmarks import plot_multilevel_granular_balls_by_label_20260902 as labelled
    from benchmarks import plot_L1_granular_balls_by_label_no_metrics_20260902 as drawing
    run = canonical("DLPFC", "151673")
    base.SELECTED_KEYS = ["DLPFC_151673"]
    base.CURRENT_RESULT_DIRS["DLPFC_151673"] = run
    result = labelled._augment_results()[0]
    apply_publication_font()
    fig = plt.figure(figsize=(4.2, 4.6))
    ax = fig.add_axes([.01, .01, .98, .98])
    drawing._plot_l1(ax, result, show_title=False)
    panel = OUT / "dlpfc_151673_l1_panel.pdf"
    fig.savefig(panel, bbox_inches="tight", pad_inches=0, dpi=380)
    plt.close(fig)
    source = PAPER / "figures/model_analysis/l1_granular_ball_cross_dataset.pdf"
    dest = OUT / source.name
    with fitz.open(source) as original:
        original_page = original[0]
        old_spans = spans(original_page)
        before = original_page.get_pixmap(alpha=False)
        before_array = np.frombuffer(before.samples, np.uint8).reshape(before.height, before.width, before.n).copy()
        old_bbox = fitz.Rect(original_page.get_image_info()[0]["bbox"])
        doc = fitz.open()
        pg = doc.new_page(width=original_page.rect.width, height=original_page.rect.height)
        # Copy the three external panels as intact PDF objects. A fresh page
        # excludes all old DLPFC points/hulls without processing shared content.
        unchanged = fitz.Rect(325, 0, pg.rect.width, pg.rect.height)
        copy_region_identity(pg, original, unchanged)
        with fitz.open(panel) as new_panel:
            pg.show_pdf_page(old_bbox, new_panel, 0, keep_proportion=True)
        replace_text_blue(pg, old_spans, {"DLPFC 151673"})
        after = pg.get_pixmap(alpha=False)
        after_array = np.frombuffer(after.samples, np.uint8).reshape(after.height, after.width, after.n)
        assert before_array.shape == after_array.shape
        delta = np.abs(before_array[:, 325:].astype(int) - after_array[:, 325:].astype(int))
        print("L1 unchanged-region render difference:", int(np.count_nonzero(delta)),
              "max", int(delta.max()), flush=True)
        assert delta.max() <= 1, "An unchanged external L1 panel changed"
        doc.save(dest, garbage=4, deflate=True)
        doc.close()
    preview(dest)
    register("l1_granular_ball_cross_dataset", {
        "status": "DLPFC panel regenerated from final_shared_config; other three panels retained as original PDF objects",
        "original_asset": rel(source), "original_asset_sha256": digest(source), "output": rel(dest),
        "changed_labels_blue": ["DLPFC 151673"], "unchanged_external_panel_max_render_channel_delta": int(delta.max()),
        "partitions": [proof(run, ("hierarchy.json", "level_1_ball_representation.npy"))] +
                      [proof(canonical(c, n), ("hierarchy.json",)) for c,n in
                       [("HBC", "Human_Breast_Cancer"), ("MBA", "Mouse_Brain_Anterior_K52"), ("HPR", "MERFISH_0.04")]],
        "color_semantics": "reference spot annotations and majority-reference ball fills; not final HGB-ST domain colors",
        "orientation": "original spatial coordinate convention retained; no rotation/recoloring of external panels"})
    print("Replaced only DLPFC L1 geometry; external PDF objects retained (render channel delta <=1).", flush=True)


def umap() -> None:
    from benchmarks import plot_current_formula3_Z_umap_20260902 as generator
    generator._ensure_umap_compatibility()
    original_family = generator._dataset_family
    generator._dataset_family = lambda p: "DLPFC" if p.name.isdigit() else original_family(p)
    original_display = generator._display_name
    generator._display_name = lambda p: f"DLPFC {p.name}" if p.name.isdigit() else original_display(p)
    apply_publication_font()
    source = PAPER / "figures/model_analysis/formula3_representation_umap.pdf"
    dest = OUT / source.name
    panels = []
    audits = []
    for name in ["151508", "151670"]:
        started = time.time()
        run = canonical("DLPFC", name)
        print("Reconstructing canonical UMAP inputs", name, flush=True)
        result = generator._load_candidate(run)
        assert result["config"]["preprocessing"]["n_components"] == 40
        assert result["config"]["preprocessing"]["diffusion_steps"] == 2
        # Saved Z is authoritative. P/F reconstruction is checked rather than
        # silently substituting an old-configuration representation.
        assert result["metrics"]["median_formula3_rerun_cosine"] > .999, result["metrics"]
        order = sorted(np.unique(result["labels"][result["valid"]]).tolist(), key=generator._natural_key)
        palette = generator._palette(order)
        embeddings = {}
        for key, features, labels, valid, ball in [
            ("P", result["p"], result["labels"], result["valid"], False),
            ("F", result["f"], result["labels"], result["valid"], False),
            ("Z", result["z"], result["ball_labels"], result["ball_valid"], True)]:
            print("UMAP", name, key, flush=True)
            embedding = generator._fit_umap(features)
            embeddings[key] = embedding
            fig = plt.figure(figsize=(4., 3.2))
            ax = fig.add_axes([0., 0., 1., 1.])
            generator._scatter(ax, embedding, labels, valid, palette, ball=ball)
            panel = OUT / f"dlpfc_{name}_umap_{key}.pdf"
            fig.savefig(panel, bbox_inches="tight", pad_inches=0, dpi=300)
            plt.close(fig)
            panels.append(panel)
        np.savez_compressed(OUT / f"dlpfc_{name}_umap_coordinates.npz", **embeddings)
        audits.append({"section": name, "partition": proof(run, ("hierarchy.json", "level_1_ball_representation.npy")),
                       "reconstruction": result["metrics"], "elapsed_seconds": time.time()-started})
    with fitz.open(source) as original:
        original_page = original[0]
        old_spans = spans(original_page)
        image_rects = [fitz.Rect(x["bbox"]) for x in original_page.get_image_info()]
        assert len(image_rects) == 15
        before = original_page.get_pixmap(alpha=False)
        before_array = np.frombuffer(before.samples, np.uint8).reshape(before.height, before.width, before.n).copy()
        doc = fitz.open()
        pg = doc.new_page(width=original_page.rect.width, height=original_page.rect.height)
        unchanged = fitz.Rect(0, 0, pg.rect.width, 795)
        copy_region_identity(pg, original, unchanged)
        for rect, panel in zip(image_rects[9:], panels):
            with fitz.open(panel) as new_panel:
                pg.show_pdf_page(rect, new_panel, 0, keep_proportion=False)
        replace_text_blue(pg, old_spans, {"DLPFC 151508", "DLPFC 151670"})
        after = pg.get_pixmap(alpha=False)
        after_array = np.frombuffer(after.samples, np.uint8).reshape(after.height, after.width, after.n)
        delta = np.abs(before_array[:790].astype(int) - after_array[:790].astype(int))
        assert delta.max() <= 1, "An unchanged external UMAP row changed"
        doc.save(dest, garbage=4, deflate=True)
        doc.close()
    preview(dest, 1350)
    register("formula3_representation_umap", {
        "status": "two DLPFC rows recomputed using final_shared_config; three external rows retained as original PDF objects",
        "original_asset": rel(source), "original_asset_sha256": digest(source), "output": rel(dest),
        "changed_labels_blue": ["DLPFC 151508", "DLPFC 151670"],
        "unchanged_external_row_max_render_channel_delta": int(delta.max()), "changed_rows": audits,
        "unchanged_rows": [proof(canonical(c,n), ("level_1_ball_representation.npy",)) for c,n in
                           [("HBC", "Human_Breast_Cancer"), ("MBA", "Mouse_Brain_Anterior_K52"), ("MOSTA", "MOSTA_E9.5_E1S1")]],
        "display_selection": "same five sections as original figure; no new annotation-based sample selection",
        "umap": {"n_neighbors":15, "min_dist":.25, "metric":"euclidean", "random_state":42,
                 "standardization":"separate per-representation feature-wise z score"},
        "color_semantics": "reference spot annotations; majority reference within each saved L1 ball",
        "interpretation": "P/F contain spots, Z contains balls; independent UMAP axes; not a same-unit accuracy comparison"})
    print("Replaced two DLPFC UMAP rows; external PDF objects retained (render channel delta <=1).", flush=True)


def qa() -> None:
    count = 0
    for key, item in STATE["assets"].items():
        if "output" not in item:
            continue
        path = ROOT / item["output"]
        with fitz.open(path) as doc:
            assert len(doc) == 1
            if normalize_blue_font(doc[0]):
                doc.saveIncr()
        item["output_sha256"] = digest(path)
        with fitz.open(path) as doc:
            text_spans = [span for _, span in spans(doc[0])]
            for title in item["changed_labels_blue"]:
                assert any(s["text"] == title and s["color"] == 255 for s in text_spans), (key, title)
        count += 1
        print("QA PASS", key, flush=True)
    assert count == 8
    STATE["verification"] = {"all_eight_assets_present": True,
                             "changed_titles_exact_pure_blue": True,
                             "changed_title_copyable_text_matches": True,
                             "visual_previews_checked": ["hbc_spatial_marker_examples", "l1_granular_ball_cross_dataset", "formula3_representation_umap"]}
    save_state()


def main() -> None:
    global STATE, RUNS
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", default=["reuse", "hbc", "l1", "umap", "qa"],
                        choices=["reuse", "hbc", "l1", "umap", "qa"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS = json.loads(INVENTORY.read_text(encoding="utf-8"))
    state_path = OUT / "manifest.json"
    STATE = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {
        "purpose":"canonical-run consistency of all included biology/representation assets",
        "original_manuscript_and_results_untouched": True,
        "revision_blue":"changed plot titles only; categorical and expression colors retain their meaning"}
    for stage in args.stages:
        print("STAGE", stage, flush=True)
        globals()[stage]()
    print("Manifest:", rel(OUT / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
