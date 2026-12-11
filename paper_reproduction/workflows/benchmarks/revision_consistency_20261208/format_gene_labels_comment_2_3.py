"""Comment 2.3: sixteen PDF gene titles only, with strict visual proof.

Original assets and manuscript sources are never written. The four revision
copies replace only regular-font spatial-gene titles with blue Times Italic.
Poppler comparisons require identical pixels outside the old/new title areas.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

import fitz
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'HGB-ST Bioinformatics/paper/latex'
SOURCE=PAPER/'figures/revision_unified_20261208/biology_representation'
OUT=PAPER/'figures/revision_comment_2_3_20261209'
FONT=Path('C:/Windows/Fonts/timesi.ttf')
TARGETS={
    'mpfc':['Bgn','Cux2','Etv1','Syt6'],
    'hpr':['Calcr','Necab1','Cyr61','Ermn'],
    'mosta':['Myl3','Dmrt2','Shh','Postn'],
    'mba':['Drd2','S100a5','Gltp','Ecrg4'],
}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def italic(span):return bool(span['flags']&2) or any(x in span['font'].lower() for x in ['italic','oblique'])

def spans(page):
    return [{**s,'direction':line['dir']} for block in page.get_text('dict')['blocks'] if 'lines' in block
            for line in block['lines'] for s in line['spans']]

def span_signature(s):
    return (s['text'],s['font'],s['flags'],round(s['size'],4),s['color'],
            tuple(round(x,3) for x in s['origin']),tuple(round(x,3) for x in s['direction']))

def word_counter(page):return Counter(w[4] for w in page.get_text('words'))

def images(doc,page):
    return sorted(hashlib.sha256(doc.extract_image(row[0])['image']).hexdigest()
                  for row in {item[0]:item for item in page.get_images(full=True)}.values())

def render(pdf,path):
    subprocess.run(['pdftoppm','-r','300','-cropbox','-singlefile','-png',str(pdf),str(path.with_suffix(''))],
                   check=True,capture_output=True)
    return np.asarray(Image.open(path).convert('RGB'))

def empty_gene_literals(doc,genes):
    """Edit raw text operands, without parsing/reserializing graphics floats."""
    found={gene:0 for gene in genes};edited=[]
    for xref in range(1,doc.xref_length()):
        if not doc.xref_is_stream(xref):continue
        original=doc.xref_stream(xref)
        if b'BT' not in original:continue
        replacements=[]
        for match in re.finditer(rb'\bBT\b.*?\bET\b',original,re.S):
            block=match.group()
            if b'8.5 Tf' not in block:continue
            literals=list(re.finditer(rb'\([^()]*\)',block))
            try:gene=b''.join(x.group()[1:-1] for x in literals).decode('utf-16-be')
            except UnicodeDecodeError:continue
            if gene not in genes:continue
            # A kerned title (Ecrg4) uses two string operands in one TJ array.
            # Empty both exact operands, retaining even its kerning number.
            assert b'TJ' in block
            for literal in literals:
                start=match.start()+literal.start()
                replacements.append((start,start+len(literal.group()),gene))
            found[gene]+=1
        if not replacements:continue
        changed=original
        for start,end,gene in sorted(replacements,reverse=True):
            changed=changed[:start]+b'()'+changed[end:]
        # Reconstruction proves that the only edited bytes are target glyph
        # operands. In particular, no plotting/path numeric literal changes.
        doc.update_stream(xref,changed,compress=True)
        edited.append({'xref':xref,'genes':list(dict.fromkeys(r[2] for r in replacements)),
          'before_decoded_sha256':hashlib.sha256(original).hexdigest(),
          'after_decoded_sha256':hashlib.sha256(changed).hexdigest(),
          'only_exact_gene_string_operands_emptied':True})
    assert all(count==1 for count in found.values()),found
    return edited

def format_one(key):
    source=SOURCE/f'{key}_supplementary_marker_svg.pdf'
    output=OUT/source.name
    original_hash=sha(source)
    doc=fitz.open(source);assert len(doc)==1
    page=doc[0];assert page.rotation==0
    original_size=list(page.rect);original_crop=list(page.cropbox);original_media=list(page.mediabox)
    original_spans=spans(page)
    selected=[]
    for gene in TARGETS[key]:
        hits=[s for s in original_spans if s['text']==gene and not italic(s)]
        assert len(hits)==1,(key,gene,hits)
        s=hits[0];assert abs(s['size']-8.5)<1e-5 and s['direction']==(1.,0.)
        selected.append(s)
    original_other=Counter(span_signature(s) for s in original_spans if s not in selected)
    original_words=word_counter(page)
    original_images=images(doc,page)
    original_streams={xref:hashlib.sha256(doc.xref_stream(xref)).hexdigest()
                      for xref in range(1,doc.xref_length()) if doc.xref_is_stream(xref)}
    font=fitz.Font(fontfile=str(FONT))
    changes=[]
    edited=empty_gene_literals(doc,TARGETS[key])
    expected_streams={**original_streams,**{x['xref']:x['after_decoded_sha256'] for x in edited}}
    page.insert_font(fontname='HGBGeneItalic',fontfile=str(FONT))
    for s in selected:
        center=(s['bbox'][0]+s['bbox'][2])/2
        # insert_text writes integer 1/1000-em PDF widths. Match those encoded
        # advances, rather than the unrounded TrueType outline metrics.
        advance=sum(int(w*1000)/1000 for w in font.char_lengths(s['text'],fontsize=1))*s['size']
        x=center-advance/2
        origin=(x,s['origin'][1])
        page.insert_text(origin,s['text'],fontname='HGBGeneItalic',fontsize=s['size'],color=(0,0,1))
        changes.append({'gene':s['text'],'before_font':s['font'],'before_flags':s['flags'],
          'fontsize_pt':s['size'],'baseline_y':s['origin'][1],'horizontal_center':center,
          'old_bbox':list(s['bbox']),'old_origin':list(s['origin']),'requested_new_origin':list(origin)})
    temporary=output.with_suffix('.tmp.pdf')
    # Retain original object numbers, streams, and graphics operator bytes.
    doc.save(temporary,garbage=0,deflate=False);doc.close();temporary.replace(output)
    with fitz.open(output) as new:
        q=new[0];assert len(new)==1 and q.rotation==0
        assert list(q.rect)==original_size and list(q.cropbox)==original_crop and list(q.mediabox)==original_media
        after_spans=spans(q);new_titles=[]
        for change in changes:
            hits=[s for s in after_spans if s['text']==change['gene'] and s['color']==255]
            assert len(hits)==1,(key,change['gene'],hits)
            s=hits[0];assert italic(s) and abs(s['size']-8.5)<1e-5
            assert abs(s['origin'][1]-change['baseline_y'])<1e-3
            assert abs((s['bbox'][0]+s['bbox'][2])/2-change['horizontal_center'])<1e-3
            change.update(new_bbox=list(s['bbox']),new_origin=list(s['origin']),
                          after_font=s['font'],after_flags=s['flags'],after_color_hex='0000ff')
            new_titles.append(s)
        assert original_words==word_counter(q)
        assert original_other==Counter(span_signature(s) for s in after_spans if s not in new_titles)
        assert original_images==images(new,q)
        assert all(hashlib.sha256(new.xref_stream(xref)).hexdigest()==expected
                   for xref,expected in expected_streams.items())
    assert sha(source)==original_hash
    qa=OUT/'qa';qa.mkdir(exist_ok=True)
    old_png=qa/f'{key}_before.png';new_png=qa/f'{key}_after.png'
    before=render(source,old_png);after=render(output,new_png)
    assert before.shape==after.shape
    different=np.any(before!=after,axis=2)
    mask=np.zeros(different.shape,dtype=bool);padding=1.0
    for change in changes:
        r=fitz.Rect(change['old_bbox'])|fitz.Rect(change['new_bbox']);r+=(-padding,-padding,padding,padding)
        change['pixel_proof_mask_bbox_pt']=list(r)
        x0=max(0,math.floor(r.x0*before.shape[1]/original_size[2]));x1=min(before.shape[1],math.ceil(r.x1*before.shape[1]/original_size[2]))
        y0=max(0,math.floor(r.y0*before.shape[0]/original_size[3]));y1=min(before.shape[0],math.ceil(r.y1*before.shape[0]/original_size[3]))
        mask[y0:y1,x0:x1]=True
    outside=int(np.count_nonzero(different&~mask))
    assert outside==0,(key,'Unexpected changes outside gene labels',outside)
    assert int(different.sum())>0
    proof={'renderer':'Poppler pdftoppm -r300 -cropbox','image_dimensions_px':list(before.shape[:2][::-1]),
      'label_mask_padding_pt':padding,'changed_pixels_total':int(different.sum()),
      'changed_pixels_outside_label_masks':outside,'all_pixels_outside_masks_identical':True,
      'before_png':rel(old_png),'before_png_sha256':sha(old_png),'after_png':rel(new_png),'after_png_sha256':sha(new_png)}
    return {'key':key,'source':rel(source),'source_sha256':original_hash,'output':rel(output),
      'output_sha256':sha(output),'page_rect_pt':original_size,'rotation':0,'changes':changes,
      'all_words_unchanged':True,'all_non_target_text_style_positions_unchanged':True,
      'image_stream_bytes_unchanged':True,'source_unchanged':True,
      'raw_stream_edits':edited,'other_original_streams_verified_unchanged':len(original_streams)-len(edited),
      'no_graphics_operator_bytes_changed':True,'pixel_proof':proof}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--only',choices=list(TARGETS));args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    keys=[args.only] if args.only else list(TARGETS)
    records=[]
    for key in keys:
        records.append(format_one(key));print('PASS label-only PDF and Poppler pixel proof:',key,flush=True)
    manifest={'status':'passed','created_UTC':datetime.now(timezone.utc).isoformat(),
      'scope':'Blue Times Italic spatial gene titles only; unchanged names,8.5pt size,baseline and horizontal center.',
      'font_file':str(FONT),'font_file_sha256':sha(FONT),'font_encoding':'embedded TrueType',
      'labels_changed':sum(len(r['changes']) for r in records),'figures':records,
      'original_assets_and_manuscript_not_written':True,'no_experiments_run':True}
    if not args.only:
        biology=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))['assets']
        existing_italic=0;final_italic=0;source_hashes={}
        gene_sets={}
        with (ROOT/biology['dlpfc_marker_svg']['selection_manifest']).open(encoding='utf-8-sig',newline='') as f:
            gene_sets['dlpfc_marker_svg']=[r['gene'] for r in csv.DictReader(f)]
        gene_sets['hbc_spatial_marker_examples']=[r['gene'] for r in biology['hbc_spatial_marker_examples']['selected_domains']]
        for key in TARGETS:
            gene_sets[key+'_marker_svg']=list(dict.fromkeys(biology[key+'_marker_svg']['heatmap_genes']+biology[key+'_marker_svg']['spatial_genes']))
        for key,genes in gene_sets.items():
            source=ROOT/biology[key]['output'];source_hashes[rel(source)]=sha(source)
            assert sha(source)==biology[key]['output_sha256']
            output=(OUT/source.name) if key not in ['dlpfc_marker_svg','hbc_spatial_marker_examples'] else source
            with fitz.open(source) as old,fitz.open(output) as new:
                before_spans=[s for s in spans(old[0]) if s['text'] in genes]
                after_spans=[s for s in spans(new[0]) if s['text'] in genes]
                assert Counter(s['text'] for s in before_spans)==Counter(s['text'] for s in after_spans)
                existing_italic+=sum(italic(s) for s in before_spans)
                final_italic+=sum(italic(s) for s in after_spans)
                assert all(italic(s) for s in after_spans)
                for gene in genes:
                    if key in ['dlpfc_marker_svg','hbc_spatial_marker_examples']:
                        assert ''.join(c for c in gene if c.isalpha()).isupper()
                    else:assert gene[0].isupper() and gene[1:]==gene[1:].lower()
        assert existing_italic==83 and final_italic==99
        manifest['all_six_molecular_figure_audit']={'existing_italic_gene_instances_preserved':83,
          'newly_italic_blue_gene_instances':16,'final_gene_instances_all_italic':99,
          'all_species_case_conventions_preserved':True,'all_gene_names_unchanged':True,
          'all_original_six_PDF_sha256':source_hashes}
    name='manifest.json' if not args.only else f'prototype_{args.only}_manifest.json'
    (OUT/name).write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PASS:',manifest['labels_changed'],'labels; all non-label pixels identical.',flush=True)

if __name__=='__main__':main()
