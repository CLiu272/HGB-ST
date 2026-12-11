"""Reflow existing PDF panels without changing data, colours, or typography.

Only existing vector/raster PDF objects are placed at new positions/scales.
The source PDFs in results and the original MOSTA comparison stay unchanged.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'HGB-ST Bioinformatics/paper/latex'
SOURCE = ROOT / 'results/marker_supplement_selection_20260905'
REPORT = ROOT / 'results/supplementary_compact_layout_20260905'


def place(page, source, clip, x, y, scale=1):
    """Copy a PDF region with a uniform scale, padding out-of-page areas."""
    clip = fitz.Rect(clip)
    actual = clip & source[0].rect
    if actual.is_empty:
        return
    rect = fitz.Rect(x + (actual.x0-clip.x0)*scale,
                     y + (actual.y0-clip.y0)*scale,
                     x + (actual.x1-clip.x0)*scale,
                     y + (actual.y1-clip.y0)*scale)
    page.show_pdf_page(rect, source, 0, clip=actual, keep_proportion=True)


def marker_portrait(key):
    src_path = SOURCE / f'{key}_supplementary_marker_svg.pdf'
    source_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()
    doc = fitz.open(src_path)
    src = doc[0]
    words = src.get_text('words')
    b = next(fitz.Rect(w[:4]) for w in words if w[4] == '(b)')
    blocks = [r for r in src.get_text('blocks') if r[6] == 0]
    title_blocks = [r for r in blocks if r[1] > b.y0 and '\nC' in r[4]]
    title_blocks.sort(key=lambda r:r[0])
    assert len(title_blocks) == 4
    centers = [(r[0]+r[2])/2 for r in title_blocks]
    step = sum(centers[i+1]-centers[i] for i in range(3))/3
    # Capture the complete heatmap, including angled gene labels and its scale.
    heat_bottom = max(r[3] for r in blocks if r[3] < b.y0-5) + 7
    heat_clip = fitz.Rect(0, 0, src.rect.width, heat_bottom)
    width, height = 600, 750
    heat_scale = width / heat_clip.width
    heat_h = heat_clip.height * heat_scale
    top = min(r[1] for r in title_blocks) - 3
    bottom = src.rect.height
    row_h = (height-heat_h-40)/2
    scale = min(row_h/(bottom-top), 278/step)
    tile_w = step*scale
    tile_h = (bottom-top)*scale
    result = fitz.open()
    page = result.new_page(width=width, height=height)
    place(page, doc, heat_clip, 0, 0, heat_scale)
    place(page, doc, b+(-1,-1,1,1), 8, heat_h+7, heat_scale)
    for i, center in enumerate(centers):
        clip = fitz.Rect(center-step/2, top, center+step/2, bottom)
        x = 150 + (i%2)*300 - tile_w/2
        y = heat_h + 24 + (i//2)*(tile_h+12)
        # Copy the entire first title separately when it adjoins '(b)'.
        # Do not split through glyphs: that can duplicate extracted characters
        # even when the visual clipping is correct.
        if i == 0 and top < b.y1+1:
            head = fitz.Rect(title_blocks[0][:4])+(-1,-1,1,1)
            cut = head.y1+1
            place(page,doc,head,x+(head.x0-clip.x0)*scale,
                  y+(head.y0-top)*scale,scale)
            rest = fitz.Rect(clip.x0,cut,clip.x1,bottom)
            place(page,doc,rest,x,y+(cut-top)*scale,scale)
        else:
            place(page,doc,clip,x,y,scale)
    out = PAPER / f'figures/biological_validation/marker_extension/{key}_supplementary_marker_svg.pdf'
    result.save(out,garbage=4,deflate=True)
    result.close()
    with fitz.open(out) as check:
        assert Counter(w[4] for w in words) == Counter(w[4] for w in check[0].get_text('words'))
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == source_hash
    return dict(key=key,source=str(src_path),source_sha256=source_hash,
                output=str(out),spatial_layout='2x2',uniform_spatial_scale=scale,
                heatmap_scale=heat_scale,output_size_pt=[width,height])


def mosta_portrait():
    src_path = PAPER / 'figures/spatial_comparisons/mosta_e95_e1s1_spatial_comparison.pdf'
    source_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()
    source = fitz.open(src_path)
    # Observed native panel centres/row bounds from the original 2x6 PDF.
    step, x0, top, row_step = 202.8, -18.95, 23.0, 226.4
    margin, gap, header = 8, 3, 24
    width = 4*step + 2*margin
    height = header + 3*row_step + 2*gap + margin
    result = fitz.open()
    page = result.new_page(width=width,height=height)
    title = fitz.Rect(530,2,650,21)
    place(page,source,title,(width-title.width)/2,2)
    for i in range(12):
        clip = fitz.Rect(x0+(i%6)*step,top+(i//6)*row_step,
                         x0+(i%6+1)*step,top+(i//6+1)*row_step)
        place(page,source,clip,margin+(i%4)*step,
              header+(i//4)*(row_step+gap))
    out = PAPER / 'figures/spatial_comparisons/mosta_e95_e1s1_spatial_comparison_portrait.pdf'
    result.save(out,garbage=4,deflate=True)
    assert hashlib.sha256(src_path.read_bytes()).hexdigest() == source_hash
    return dict(key='mosta_comparison',source=str(src_path),source_sha256=source_hash,
                output=str(out),layout='3x4',output_size_pt=[width,height])


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    records=[marker_portrait(key) for key in ['mpfc','hpr','mosta','mba']]
    records.append(mosta_portrait())
    (REPORT/'figure_reflow_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print('Reflowed four marker figures and the MOSTA comparison; original sources unchanged.')


if __name__ == '__main__':
    main()
