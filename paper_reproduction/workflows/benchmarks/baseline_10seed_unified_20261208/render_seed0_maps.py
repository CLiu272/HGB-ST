"""Revision-only spatial comparisons from the unified experiment's saved seed 0.

Raw predictions are scored before Hungarian alignment, which changes display
colours only. All old figures and experiment outputs are read-only sources.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='2'
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.external_official_20260811.plot_spatial_2x6_completed import (
    METHODS,align_for_display,_categorical_palette,_add_class_legend)
from benchmarks.histology_overlay_review_20260814.generate_review import (
    _load_visium,_palette,_plot_overlay,_style)
from benchmarks.publication_validation_20260814.prepare_histology_overlay_all_methods import _add_legend
from benchmarks.external_official_20260811.common import _PREPROCESSING,load_manifest

BASE=ROOT/'results/baseline_10seed_unified_20261208'
OUT=ROOT/'HGB-ST Bioinformatics/paper/latex/figures/baseline_10seed_unified_20261208/spatial'
OLD=ROOT/'HGB-ST Bioinformatics/paper/latex/figures/spatial_comparisons'
DATASETS=['Human_Breast_Cancer','Mouse_Brain_Anterior_K52','MOSTA_E9.5_E1S1','STARmap_visual_cortex']
TITLES=['Human Breast Cancer','Mouse Brain Anterior','MOSTA E9.5 E1S1','STARmap Visual Cortex']
STEMS=['hbc_histology_all_methods','mouse_brain_anterior_histology_all_methods',
       'mosta_e95_e1s1_spatial_comparison_portrait','starmap_visual_cortex_spatial_comparison']
BLUE='#0000ff'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def canon(dataset):return 'Mouse_Brain_Anterior_K52' if dataset=='Mouse_Brain_Anterior' else dataset
def read_vector(path,spots):
    frame=pd.read_csv(path,dtype={'spot':str})
    assert frame.spot.is_unique and set(frame.spot)==set(spots),str(path)
    col='prediction' if 'prediction' in frame else 'hgb_st_cluster'
    return frame.set_index('spot').loc[spots,col].to_numpy()

def sources():
    records={}
    for directory in ['shared','neural','r_methods']:
        frame=pd.read_csv(BASE/directory/'runs.csv')
        frame=frame.loc[frame.seed.eq(0)]
        for r in frame.to_dict('records'):
            assert r['status'] in ['completed','success'],r
            key=(canon(r['dataset']),r['method'])
            assert key not in records,key
            records[key]=r
    # Prefer all twelve fresh native-R seed-0 reruns over the legacy vectors.
    # A complete validation branch is required before any final render.
    fresh=BASE/'r_methods/r_seed0_fresh/runs.csv'
    progress=json.loads(fresh.with_name('progress.json').read_text(encoding='utf-8'))
    assert progress['complete'] and progress['n_failed']==0
    fresh_rows=pd.read_csv(fresh)
    assert len(fresh_rows)==12 and fresh_rows.seed.eq(0).all()
    fresh_keys=[(canon(r['dataset']),r['method']) for r in fresh_rows.to_dict('records')]
    assert len(set(fresh_keys))==12
    assert set(fresh_keys)=={(d,m) for d in DATASETS for m in ['BayesSpace','BASS','DR-SC']}
    for r in fresh_rows.to_dict('records'):
        assert r.get('status','success') in ['completed','success'],r
        records[(canon(r['dataset']),r['method'])]=r
    # No render until all forty baseline seed-0 records have been published.
    expected={(d,m) for d in DATASETS for m in METHODS if m!='HGB-ST'}
    assert set(records)==expected,{'missing':sorted(expected-set(records))}
    inventory=ROOT/'results/revision_unified_20261208/canonical_runs.json'
    for r in json.loads(inventory.read_text(encoding='utf-8'))['runs']:
        if r['dataset'] in DATASETS:
            records[(r['dataset'],'HGB-ST')]={**r,'method':'HGB-ST','config_path':r['config_path']}
    assert len(records)==44
    return records,inventory

def old_sources():
    result={}
    for filename in ['histology_overlay_all_methods_manifest.csv','nonvisium_current_revision_manifest.csv']:
        for r in pd.read_csv(OLD/filename).to_dict('records'):
            if isinstance(r.get('prediction_file'),str) and r['prediction_file']:
                result[(canon(r['dataset']),r['method'])]=ROOT/r['prediction_file']
    return result

def load_nonvisium(dataset):
    # Load reference names only; plotting uses the exact already-frozen physical
    # coordinates and spot order used for the repeated baseline experiments.
    raw_spec=load_manifest()[dataset]
    raw=_PREPROCESSING.load_spatial_data(Path(raw_spec['path']),label_key=raw_spec['label_key'])
    cache=ROOT/'results/baseline_10seed_unified_20261208/shared/inputs'/dataset/'frozen_input.npz'
    x=np.load(cache,allow_pickle=False)
    assert np.array_equal(np.asarray(raw.obs_names).astype(str),x['spots'])
    assert np.array_equal(np.asarray(raw.labels,dtype=np.int64),x['truth']), 'Reference-name code order differs.'
    return x['spots'],x['truth'],x['spatial'],list(raw.label_names),cache

def prepare_panels(dataset,spots,truth,records,previous):
    panels=[('Reference annotation',truth,None,False)]
    audit=[]
    for method in METHODS:
        r=records[(dataset,method)];path=ROOT/r['prediction_path']
        labels=read_vector(path,spots)
        ari=float(adjusted_rand_score(truth,labels))
        nmi=float(normalized_mutual_info_score(truth,labels,average_method='arithmetic'))
        assert abs(ari-float(r['ARI']))<1e-12 and abs(nmi-float(r['NMI']))<1e-12,(dataset,method)
        expected=r.get('prediction_sha256',r.get('predictions_sha256'))
        if method=='HGB-ST':expected=r['sha256']['prediction']
        assert expected==sha(path),(dataset,method,'prediction hash')
        before=previous.get((dataset,method))
        equivalent=None if before is None else bool(adjusted_rand_score(labels,read_vector(before,spots))>1-1e-12)
        # Existing HGB panels already use the same canonical seed-0 partition.
        changed=equivalent is not True
        aligned=align_for_display(truth,labels)
        panels.append((method,aligned,ari,changed))
        config=ROOT/r['config_path']
        audit.append({'dataset':dataset,'method':method,'seed':0,'n_spots':len(spots),
          'ground_truth_k':int(np.unique(truth).size),'predicted_k':int(np.unique(labels).size),
          'ARI':ari,'NMI':nmi,'prediction_path':rel(path),'prediction_sha256':sha(path),
          'config_path':rel(config),'config_sha256':sha(config),'profile_link':rel(config),
          'old_prediction_path':None if before is None else rel(before),
          'old_prediction_sha256':None if before is None else sha(before),
          'same_partition_as_previous_panel':equivalent,'blue_method_and_score_title':changed,
          'alignment':'Hungarian labels for display only; original labels used for all scores'})
    return panels,audit

def save(figure,stem):
    paths=[]
    for suffix,dpi in [('pdf',250),('png',220)]:
        path=OUT/f'{stem}.{suffix}'
        figure.savefig(path,dpi=dpi,bbox_inches='tight')
        paths.append({'path':rel(path),'sha256':sha(path)})
    plt.close(figure)
    return paths

def extend_names(names,panels):
    """Keep annotated colours and distinguish surplus, unmatched domains."""
    size=max(len(names),max(int(np.max(labels))+1 for _,labels,_,_ in panels))
    return list(names)+[f'Unmatched predicted domain {i+1}' for i in range(size-len(names))]

def plot_histology(dataset,title,stem,records,previous):
    data=_load_visium(dataset,title,outline_boundaries=dataset=='Mouse_Brain_Anterior_K52')
    spots=np.asarray(data.data.obs_names).astype(str)
    panels,audit=prepare_panels(dataset,spots,data.truth,records,previous)
    annotated_names=list(data.class_names)
    data.class_names=extend_names(annotated_names,panels)
    cmap,norm=_palette(len(data.class_names))
    fig=plt.figure(figsize=(19.4,6.65),constrained_layout=True)
    outer=fig.add_gridspec(1,2,width_ratios=[12,1.7]);grid=outer[0,0].subgridspec(2,12)
    for i,(method,labels,ari,changed) in enumerate(panels):
        ax=fig.add_subplot(grid[i//6,2*(i%6):2*(i%6)+2])
        _plot_overlay(ax,data,labels,cmap,norm,point_scale=.54)
        ax.set_title(method if ari is None else f'{method}\nARI={ari:.3f}',fontsize=13.3,pad=3,
                     color=BLUE if changed else 'black')
    _add_legend(fig.add_subplot(outer[0,1]),data,cmap)
    fig.suptitle(title,fontsize=20)
    return audit,save(fig,stem),{'layout':'2x6 + external right legend','histology_display_only':True,
      'coordinates':data.coordinate_source,'image':data.image_source,'class_names':annotated_names,
      'legend_names':data.class_names,'original_annotated_class_colors_preserved':True,
      'palette':list(cmap.colors),'coordinate_sha256':hashlib.sha256(data.spatial_hires.tobytes()).hexdigest()}

def plot_nonvisium(dataset,title,stem,records,previous):
    spots,truth,xy,names,cache=load_nonvisium(dataset)
    panels,audit=prepare_panels(dataset,spots,truth,records,previous)
    annotated_names=list(names);names=extend_names(names,panels)
    cmap,norm=_categorical_palette(len(names))
    portrait=dataset=='MOSTA_E9.5_E1S1'
    fig=plt.figure(figsize=(13.3,10.8) if portrait else (19.4,4.35),constrained_layout=True)
    outer=fig.add_gridspec(1,2,width_ratios=[12,1.65] if portrait else [12,1.42])
    nrows,ncols=(3,4) if portrait else (2,6)
    grid=outer[0,0].subgridspec(nrows,ncols,wspace=.10,hspace=.09 if portrait else .03)
    size=max(2.,min(7.,10500./len(truth)))
    for i,(method,labels,ari,changed) in enumerate(panels):
        ax=fig.add_subplot(grid[i//ncols,i%ncols])
        ax.scatter(xy[:,0],xy[:,1],c=labels,cmap=cmap,norm=norm,s=size,linewidths=0,rasterized=True)
        ax.invert_yaxis();ax.set_aspect('equal');ax.axis('off')
        ax.set_title(method if ari is None else f'{method}\nARI={ari:.3f}',fontsize=11.0 if portrait else 9.2,
                     pad=2.5,color=BLUE if changed else 'black')
        if not portrait and i>=6:ax.set_anchor('N')
    _add_class_legend(fig,fig.add_subplot(outer[0,1]),names,cmap)
    fig.suptitle(title,fontsize=15 if portrait else 14)
    return audit,save(fig,stem),{'layout':f'{nrows}x{ncols} + external right legend',
      'coordinates':'Unchanged original physical x,y; invert_yaxis only, no rotation/transposition',
      'frozen_input':rel(cache),'frozen_input_sha256':sha(cache),'class_names':annotated_names,
      'legend_names':names,'original_annotated_class_colors_preserved':True,'palette':list(cmap.colors),
      'coordinate_sha256':hashlib.sha256(xy.tobytes()).hexdigest()}

def main():
    records,inventory=sources();previous=old_sources();OUT.mkdir(parents=True,exist_ok=True);_style()
    allrows=[];datasets=[]
    guarded={p:sha(p) for p in previous.values()}
    protected_figures={}
    for folder in [OLD,OUT.parents[1]/'revision_unified_20261208/spatial']:
        for stem in STEMS:
            path=folder/f'{stem}.pdf'
            if path.exists():protected_figures[rel(path)]=sha(path)
    for dataset,title,stem in zip(DATASETS,TITLES,STEMS):
        draw=plot_histology if dataset in DATASETS[:2] else plot_nonvisium
        rows,files,metadata=draw(dataset,title,stem,records,previous)
        allrows.extend(rows);datasets.append({'dataset':dataset,'outputs':files,**metadata})
        print('Rendered',dataset,flush=True)
    assert all(sha(p)==s for p,s in guarded.items())
    assert all(sha(ROOT/p)==s for p,s in protected_figures.items())
    pd.DataFrame(allrows).to_csv(OUT/'seed0_map_manifest.csv',index=False)
    manifest={'source_inventory':rel(inventory),'source_inventory_sha256':sha(inventory),
      'evaluation':'Ten seeded evaluations use fixed method-specific profiles; figures show prespecified seed0.',
      'blue_titles':'Changed seed0 partition or newly included panel; categorical palette unchanged.',
      'all_scores_recomputed_before_display_alignment':True,'original_prediction_sources_unchanged':True,
      'protected_figures_sha256':protected_figures,
      'datasets':datasets,'runs':allrows}
    (OUT/'seed0_map_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PASS: 44 seed0 method panels, four reference panels, and provenance saved.',flush=True)

if __name__=='__main__':main()
