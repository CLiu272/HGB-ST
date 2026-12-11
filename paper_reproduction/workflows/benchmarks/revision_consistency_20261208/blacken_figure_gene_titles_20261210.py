"""Change only sixteen blue italic PDF gene titles to black.

Raw overlay color operators are patched without parsing/rebuilding graphics.
Original blue PDFs, manuscript sources, and all other figures are read-only.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess

import fitz
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'HGB-ST Bioinformatics/paper/latex'
SOURCE=PAPER/'figures/revision_comment_2_3_20261209'
OUT=PAPER/'figures/revision_figure_font_black_20261210'
TARGETS={'mpfc':['Bgn','Cux2','Etv1','Syt6'],
         'hpr':['Calcr','Necab1','Cyr61','Ermn'],
         'mosta':['Myl3','Dmrt2','Shh','Postn'],
         'mba':['Drd2','S100a5','Gltp','Ecrg4']}
BLUE=b'0 0 1 RG 0 0 1 rg'
BLACK=b'0 0 0 RG 0 0 0 rg'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def italic(s):return bool(s['flags']&2) or 'italic' in s['font'].lower()
def spans(page):
    return [{**s,'direction':line['dir']} for block in page.get_text('dict')['blocks'] if 'lines' in block
            for line in block['lines'] for s in line['spans']]
def signature(s):
    return (s['text'],s['font'],s['flags'],s['size'],s['color'],tuple(s['bbox']),tuple(s['origin']),tuple(s['direction']))
def words(page):return Counter(w[4] for w in page.get_text('words'))
def render(pdf,path):
    subprocess.run(['pdftoppm','-r','300','-cropbox','-singlefile','-png',str(pdf),str(path.with_suffix(''))],
                   check=True,capture_output=True)
    return np.asarray(Image.open(path).convert('RGB'))

def format_one(key,genes):
    source=SOURCE/f'{key}_supplementary_marker_svg.pdf';output=OUT/source.name
    source_sha=sha(source);doc=fitz.open(source);assert len(doc)==1
    page=doc[0];assert page.rotation==0
    dimensions=(tuple(page.rect),tuple(page.mediabox),tuple(page.cropbox),page.rotation)
    before_spans=spans(page);titles=[]
    for gene in genes:
        hits=[s for s in before_spans if s['text']==gene and s['color']==255]
        assert len(hits)==1,(key,gene,hits)
        assert italic(hits[0]) and hits[0]['size']==8.5
        titles.append(hits[0])
    other_text=Counter(signature(s) for s in before_spans if s not in titles)
    all_words=words(page)
    original_streams={x:(digest(doc.xref_stream(x)),digest(doc.xref_stream_raw(x)))
                      for x in range(1,doc.xref_length()) if doc.xref_is_stream(x)}
    stream_edits=[]
    for x in page.get_contents():
        data=doc.xref_stream(x)
        if b'/HGBGeneItalic' not in data:continue
        assert data.count(b'BT')==data.count(b'ET')==1
        assert b'/HGBGeneItalic 8.5 Tf' in data and data.count(BLUE)==1
        changed=data.replace(BLUE,BLACK,1)
        assert changed.replace(BLACK,BLUE,1)==data
        doc.update_stream(x,changed,compress=True)
        stream_edits.append({'xref':x,'before_decoded_sha256':digest(data),
                             'after_decoded_sha256':digest(changed),
                             'only_stroke_and_fill_blue_changed_to_black':True})
    assert len(stream_edits)==4
    temporary=output.with_suffix('.tmp.pdf');doc.save(temporary,garbage=0,deflate=False);doc.close();temporary.replace(output)
    changed_xrefs={r['xref'] for r in stream_edits};new_streams={r['xref']:r['after_decoded_sha256'] for r in stream_edits}
    with fitz.open(output) as result:
        q=result[0];assert len(result)==1
        assert (tuple(q.rect),tuple(q.mediabox),tuple(q.cropbox),q.rotation)==dimensions
        final_spans=spans(q);new_titles=[];label_records=[]
        for old in titles:
            hits=[s for s in final_spans if s['text']==old['text'] and s['origin']==old['origin']]
            assert len(hits)==1
            new=hits[0];assert new['color']==0 and italic(new)
            assert {k:v for k,v in old.items() if k!='color'}=={k:v for k,v in new.items() if k!='color'}
            new_titles.append(new)
            label_records.append({'gene':old['text'],'font':new['font'],'font_flags':new['flags'],
              'fontsize_pt':new['size'],'origin':list(new['origin']),'bbox':list(new['bbox']),
              'before_color_hex':'0000ff','after_color_hex':'000000',
              'font_size_position_and_text_identical':True})
        assert Counter(signature(s) for s in final_spans if s not in new_titles)==other_text
        assert words(q)==all_words
        for x,(decoded,raw) in original_streams.items():
            if x in changed_xrefs:assert digest(result.xref_stream(x))==new_streams[x]
            else:
                assert digest(result.xref_stream(x))==decoded
                assert digest(result.xref_stream_raw(x))==raw
    assert sha(source)==source_sha
    qa=OUT/'qa';qa.mkdir(exist_ok=True)
    old_png=qa/f'{key}_blue_before.png';new_png=qa/f'{key}_black_after.png'
    before=render(source,old_png);after=render(output,new_png);assert before.shape==after.shape
    differences=np.any(before!=after,axis=2)
    def title_mask(padding):
        mask=np.zeros(differences.shape,dtype=bool)
        for label in label_records:
            r=fitz.Rect(label['bbox'])+(-padding,-padding,padding,padding)
            x0=max(0,math.floor(r.x0*before.shape[1]/dimensions[0][2]));x1=min(before.shape[1],math.ceil(r.x1*before.shape[1]/dimensions[0][2]))
            y0=max(0,math.floor(r.y0*before.shape[0]/dimensions[0][3]));y1=min(before.shape[0],math.ceil(r.y1*before.shape[0]/dimensions[0][3]))
            mask[y0:y1,x0:x1]=True
        return mask
    strict_outside=int(np.count_nonzero(differences&~title_mask(0)))
    outside=int(np.count_nonzero(differences&~title_mask(1.0)));assert outside==0,(key,'Outside-padded-title pixel changes',outside)
    assert differences.any()
    return {'key':key,'source':rel(source),'source_sha256':source_sha,'output':rel(output),'output_sha256':sha(output),
      'titles':label_records,'stream_edits':stream_edits,'unmodified_original_streams':len(original_streams)-4,
      'all_other_decoded_and_raw_stream_bytes_identical':True,'all_text_words_unchanged':True,
      'all_other_text_style_and_positions_identical':True,'image_and_graphics_streams_unchanged':True,
      'page_dimensions_and_rotation_unchanged':True,'original_source_unchanged':True,
      'pixel_proof':{'renderer':'Poppler pdftoppm -r300 -cropbox','image_dimensions_px':list(before.shape[:2][::-1]),
        'mask':'Target title bounding boxes padded 1pt, matching the original italic-title validation; covers italic glyph overhang and antialiasing',
        'padding_pt':1.0,'changed_pixels_outside_unpadded_title_bboxes':strict_outside,'changed_pixels_total':int(differences.sum()),
        'changed_pixels_outside_target_titles':outside,'all_outside_pixels_identical':True,
        'before_png':rel(old_png),'before_png_sha256':sha(old_png),'after_png':rel(new_png),'after_png_sha256':sha(new_png)}}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]
    for key,genes in TARGETS.items():
        records.append(format_one(key,genes));print('PASS black-only title update and 1pt-padded-title pixel proof:',key,flush=True)
    assert sum(len(r['titles']) for r in records)==16
    assert all(sha(ROOT/r['source'])==r['source_sha256'] for r in records)
    manifest={'status':'passed','created_UTC':datetime.now(timezone.utc).isoformat(),
      'scope':'Only sixteen existing blue Times Italic spatial-gene title colors changed to black in new PDF copies.',
      'titles_changed':16,'font_size_baseline_position_names_and_case_preserved':True,
      'old_blue_assets_and_original_figures_unchanged':True,'manuscript_and_other_figures_not_written':True,
      'no_experiments_or_replotting':True,'figures':records}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PASS:16 black italic titles; zero outside-1pt-padded-title Poppler pixel changes on all4 figures.',flush=True)

if __name__=='__main__':main()
