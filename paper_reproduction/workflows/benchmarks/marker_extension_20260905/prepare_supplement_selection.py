"""Eight non-redundant marker/SVG panels, grouped into four supplement figures.

No cross-section recurrence, re-clustering, or changes to statistical thresholds.
The current manuscript's previously displayed marker symbols are excluded.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pypdf import PdfReader

from run_marker_extension import ROOT, OUT as ANALYSIS, load, order_rows, select_markers, specs

sys.path.insert(0, str(ROOT / 'benchmarks'))
from publication_figure_style import apply_publication_font
apply_publication_font()

DEST = ROOT / 'results/marker_supplement_selection_20260905'
PAPER = ROOT / 'HGB-ST Bioinformatics/paper/latex'
FIG = PAPER / 'figures/biological_validation/marker_extension'
SELECTION = [
    dict(key='mpfc',family='mPFC',section='BZ5',title='mPFC STARmap BZ5',
         focus=None, spatial=[3,1,0,2],reason='Four-layer organization under a 166-gene assay; one section only.'),
    dict(key='hpr',family='HPR',section='MERFISH_0.04',title='HPR MERFISH 0.04',
         focus=None, spatial=[4,5,0,3],reason='Eight hypothalamic domains under a 155-gene assay; one section only.'),
    dict(key='mosta',family='MOSTA',section='MOSTA_E9.5_E1S1',title='MOSTA E9.5 E1S1',
         focus=None, spatial=[8,2,5,0],reason='Embryonic tissue diversity, extending beyond adult cortical and tumour markers.'),
    dict(key='mba',family='MBA',section='Mouse_Brain_Anterior_K52',title='Mouse Brain Anterior',
         focus=[14,47,3,31,30,5,39,13],spatial=[3,30,39,13],
         reason='Eight illustrative domains spanning cortical, striatal, olfactory, fibre-tract and ventricular annotations; not an exhaustive 52-domain validation.'),
]
OLD_FIGURES = [PAPER/'figures/dlpfc/dlpfc_151673_current_marker_svg.pdf',
               PAPER/'figures/biological_validation/hbc_spatial_marker_examples.pdf',
               PAPER/'figures/biological_validation/marker_svg_grouped_expression_main.pdf']
EXCLUDED = set('MGP ENC1 HPCAL1 NEFL NEFM IGLC2 IGKC PCP4 SYT1 KRT17 DIRAS2 S100B TF '
    'CCL19 C1QA CSTA LINC00645 CRISP3 CXCL14 CAMK2N1 MEG3 MALAT1 PTGDS '
    'SPARCL1 LAMP5 NRSN1 CPLX1 RAB3C 3110035E14RIK MBP MOBP SYN1 ZMAT4'.split())


def write_fig(fig,path):
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'),dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def draw_heatmap(fig,rect,log,genes,labels,rows,selected,base_font=9):
    ids=pd.Index(genes).get_indexer(selected.gene); assert (ids>=0).all()
    all_clusters=np.unique(labels)
    all_means=np.array([np.asarray(log[labels==c][:,ids].mean(0)).ravel() for c in all_clusters])
    # In MBA, normalisation uses all 52 domains, not only the eight plotted rows.
    scaled=(all_means-all_means.min(0))/np.maximum(np.ptp(all_means,axis=0),1e-12)
    means=all_means[pd.Index(all_clusters).get_indexer([r.cluster for r in rows])]
    z=scaled[pd.Index(all_clusters).get_indexer([r.cluster for r in rows])]
    ax=fig.add_axes(rect)
    im=ax.imshow(z,cmap='Blues',vmin=0,vmax=1,interpolation='none',aspect='auto')
    ax.set_yticks(range(len(rows)),[f'C{r.cluster} | {str(r.annotation)}' for r in rows],fontsize=base_font)
    ax.set_xticks(range(len(selected)),selected.gene,rotation=58,ha='right',fontstyle='italic',fontsize=base_font)
    ax.tick_params(length=2.5,width=.6)
    ax.set_xticks(np.arange(-.5,len(selected)),minor=True)
    ax.set_yticks(np.arange(-.5,len(rows)),minor=True)
    ax.grid(which='minor',color='white',lw=.35); ax.tick_params(which='minor',length=0)
    groups=selected.cluster.to_numpy(); start=0
    for end in range(1,len(groups)+1):
        if end==len(groups) or groups[end]!=groups[start]:
            left,right=start-.43,end-.57
            ax.plot([left,left,right,right],[1.014,1.045,1.045,1.014],
                    transform=ax.get_xaxis_transform(),clip_on=False,color='#4c4c4c',lw=.9)
            ax.text((left+right)/2,1.064,f'C{groups[start]}',transform=ax.get_xaxis_transform(),
                    ha='center',va='bottom',fontsize=base_font)
            if end<len(groups): ax.axvline(end-.5,color='#747474',lw=.6)
            start=end
    cax=fig.add_axes([rect[0]+rect[2]+.018,rect[1],.013,rect[3]])
    cb=fig.colorbar(im,cax=cax,ticks=[0,.5,1]); cb.ax.tick_params(labelsize=base_font-1,width=.6,length=2)
    cb.set_label('Scaled mean log expression',fontsize=base_font)
    ax.set_ylabel('HGB-ST domain',fontsize=base_font+1)
    return means


def draw_spatial(fig,rect,log,genes,xy,chosen,base_font=10):
    left,bottom,width,height=rect; gap=.028; cell=(width-3*gap)/4
    size=float(np.clip(10000/len(xy),1.6,10))
    display=[]
    for i,r in enumerate(chosen.itertuples()):
        pos=[left+i*(cell+gap),bottom+.10*height,cell,.84*height]
        ax=fig.add_axes(pos)
        values=log[:,np.flatnonzero(genes==r.gene)[0]].toarray().ravel()
        vmax=max(float(np.quantile(values,.99)),float(values.max())*.1,1e-6)
        order=np.argsort(values)
        im=ax.scatter(xy[order,0],xy[order,1],s=size,c=values[order],cmap='Blues',vmin=0,vmax=vmax,linewidths=0)
        ax.set_aspect('equal'); ax.invert_yaxis(); ax.set_axis_off()
        ax.set_title(f'{r.gene}\nC{r.cluster} | {r.annotation}',fontsize=base_font,pad=7)
        cax=fig.add_axes([pos[0]+cell*.16,bottom,cell*.68,.012])
        cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[0,vmax])
        cb.ax.set_xticklabels(['0',f'{vmax:.1f}']); cb.ax.tick_params(labelsize=base_font-1,length=2,width=.5)
        display.append({'gene':r.gene,'cluster':r.cluster,'vmax_log_expression':vmax})
    return display


def main():
    DEST.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    (DEST/'panels').mkdir(exist_ok=True)
    old_text='\n\n'.join(str(p)+'\n'+'\n'.join(page.extract_text() for page in PdfReader(p).pages) for p in OLD_FIGURES)
    (DEST/'existing_marker_figure_text.txt').write_text(old_text,encoding='utf-8')
    pd.DataFrame({'excluded_symbol_casefold':sorted(EXCLUDED)}).to_csv(DEST/'excluded_existing_marker_genes.csv',index=False)
    source_specs={(f,n):(p,c) for f,n,p,c in specs()}
    manifests=[]; all_selected=[]; all_spatial=[]
    for item in SELECTION:
        family,name=item['family'],item['section']; source=ANALYSIS/family/name
        p,cfg=source_specs[(family,name)]
        log,linear,genes,obs,xy,truth,labels,provenance=load(family,name,cfg,p.parent/'spot_clusters.csv')
        anns=pd.read_csv(source/'cluster_annotation_map.csv')
        if item['focus'] is None: rows=order_rows(anns,family)
        else:
            lookup={r.cluster:r for r in anns.itertuples()}; rows=[lookup[c] for c in item['focus']]
        # Full passing set, not only the previously plotted two candidates.
        de=pd.read_csv(source/'significant_candidate_markers.csv.gz')
        de=de[~de.gene.str.upper().isin(EXCLUDED)]
        selected=select_markers(de,rows,k=2)
        assert not (set(selected.gene.str.upper())&EXCLUDED)
        assert len(selected)>0
        chosen=pd.concat([selected[selected.cluster==c].head(1) for c in item['spatial']],ignore_index=True)
        assert len(chosen)==4, 'Every spatial exemplar must pass both tests'
        for tab,kind in [(selected,'heatmap'),(chosen,'spatial')]:
            tab.insert(0,'section',name); tab.insert(0,'family',family); tab.insert(0,'display',kind)
        all_selected.append(selected); all_spatial.append(chosen)
        fig=plt.figure(figsize=(9.2,4.4))
        means=draw_heatmap(fig,[.20,.29,.68,.55],log,genes,labels,rows,selected,9)
        fig.text(.02,.97,item['title'],fontsize=13,fontweight='bold',va='top')
        write_fig(fig,DEST/'panels'/f'{item["key"]}_marker_svg_heatmap')
        pd.DataFrame(means,index=[f'C{r.cluster}|{r.annotation}' for r in rows],columns=selected.gene).to_csv(DEST/f'{item["key"]}_heatmap_unscaled_means.csv')
        fig=plt.figure(figsize=(9.2,3.1)); display=draw_spatial(fig,[.025,.12,.95,.66],log,genes,xy,chosen,10)
        fig.text(.02,.98,item['title'],fontsize=13,fontweight='bold',va='top')
        write_fig(fig,DEST/'panels'/f'{item["key"]}_spatial_marker_svg')
        # Journal-width composite: one heatmap and one row of four spatial genes.
        fig=plt.figure(figsize=(8.5,6.1))
        draw_heatmap(fig,[.20,.61,.68,.27],log,genes,labels,rows,selected,8)
        fig.text(.02,.975,'(a)',fontsize=12,fontweight='bold',va='top')
        fig.text(.51,.975,item['title'],fontsize=12,fontweight='bold',ha='center',va='top')
        fig.text(.02,.405,'(b)',fontsize=12,fontweight='bold',va='top')
        draw_spatial(fig,[.025,.06,.95,.285],log,genes,xy,chosen,8.5)
        write_fig(fig,DEST/f'{item["key"]}_supplementary_marker_svg')
        shutil.copy2(DEST/f'{item["key"]}_supplementary_marker_svg.pdf',FIG/f'{item["key"]}_supplementary_marker_svg.pdf')
        entry={**item,**provenance,'displayed_clusters':[r.cluster for r in rows],
            'n_heatmap_genes':len(selected),'heatmap_genes':selected.gene.tolist(),
            'spatial_genes':chosen.gene.tolist(),'display_caps':display,
            'excluded_existing_genes':sorted(EXCLUDED),'source_statistics':str(source/'significant_candidate_markers.csv.gz'),
            'source_statistics_sha256':hashlib.sha256((source/'significant_candidate_markers.csv.gz').read_bytes()).hexdigest(),
            'overlap_with_existing_marker_symbols':[], 'cross_section_recurrence_included':False}
        manifests.append(entry)
        print(item['title'], '| heatmap:',','.join(selected.gene), '| spatial:',','.join(chosen.gene),flush=True)
    pd.concat(all_selected,ignore_index=True).to_csv(DEST/'selected_heatmap_gene_statistics.csv',index=False)
    pd.concat(all_spatial,ignore_index=True).to_csv(DEST/'selected_spatial_gene_statistics.csv',index=False)
    (DEST/'selection_manifest.json').write_text(json.dumps(manifests,indent=2,ensure_ascii=False),encoding='utf-8')
    # Audit information remains outside the manuscript to avoid bloating captions.
    audit=['# 补充marker/SVG图筛选说明','',
           '选择8个面板，组成4幅补充图；每个数据一张分组蓝色表达热图 + 一张含4个基因的空间表达图。',
           '未选择任何跨切片复现图、Jaccard、稳定性或复现频率统计。',
           '不再重复DLPFC 151673、HBC与STARmap visual cortex的已有marker分析。',
           '既有正文和补充材料的三份marker图已提取文字核对；显示过的基因按不区分大小写的symbol排除。此规则不等于严格的跨物种同源基因审计。',
           '', '| 新增图 | 数据 | 热图范围 | 空间表达基因 |', '|---|---|---|---|']
    for m in manifests:
        audit.append(f'| {m["key"]} | {m["title"]} | {len(m["displayed_clusters"])}个预测域，{m["n_heatmap_genes"]}个基因 | {", ".join(m["spatial_genes"])} |')
    audit += ['', 'MBA只显示来自52域划分的8个解剖范围不同的示例域，不声称全部52域均得到生物学确认。列缩放使用全部52个域的均值范围，未仅在8个示例域内重新增强对比。',
              '热图与空间图重复展示同一候选，是域均值和未平滑spot表达两种视角的互补，不是独立重复实验。',
              'mPFC BZ5与HPR 0.04沿用已有空间比较的代表切片，以增加新的分子层面信息；不依据跨切片marker复现结果选切片。',
              'MOSTA和MBA使用既有标签辅助选择的开发配置；选取示例域和候选基因同样属于探索性展示，而非盲测。',
              '所有marker仍需通过原分析中的Welch/BH、效应量、检出率及Moran I筛选。本次仅筛选展示，不改变阈值、不重新训练、不改写聚类标签。',
              'matched注释只是事后参考对应；例如MOSTA存在Unmatched域，保留C编号而不自行编造解剖身份。']
    (DEST/'SELECTION_README_CN.md').write_text('\n'.join(audit),encoding='utf-8')


if __name__=='__main__': main()
