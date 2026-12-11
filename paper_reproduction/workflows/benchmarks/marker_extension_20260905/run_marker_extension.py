"""Descriptive marker analysis of frozen current-model partitions (no inference).

All expression statistics are calculated before any spatial or ball pooling.
This is post-clustering characterisation, not selection-adjusted DE inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, t
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests

from audit_inputs import ROOT, specs

OUT = ROOT / 'results/marker_extension_20260905'
RAW_ROOT = Path('E:/研究数据/生信数据集/STDatasets/STCData/STCData')
PALETTE = ['#547fa9','#efa35f','#65a557','#d96d70','#9273aa','#6bb5b1','#deb949','#a88876']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,
                     'savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})

# Fixed contextual panels; availability is recorded before selecting any markers.
# These describe molecular programmes, not definitive one-gene anatomical labels.
NEURAL = {
    'Superficial cortical': ['Reln','Lamp5','Cux1','Cux2'],
    'Deep cortical': ['Rorb','Bcl11b','Fezf2','Tle4','Foxp2'],
    'GABA-associated': ['Gad1','Gad2','Slc32a1'],
    'Myelin-associated': ['Mbp','Plp1','Mog','Mag'],
    'Astroglial': ['Aqp4','Aldh1l1','Gfap'],
}
PANELS = {
    'DLPFC': NEURAL, 'mPFC': NEURAL, 'STARmap': NEURAL, 'MBA': NEURAL,
    'HPR': {'Neuropeptides':['Avp','Oxt','Gal','Crh','Adcyap1'],
            'Neurotransmission':['Gad1','Gad2','Slc17a6','Slc32a1'],
            'Hormone receptors':['Esr1','Ar'],
            'Astroglial':['Aqp4','Aldh1l1','Gfap'],
            'Myelin-associated':['Mbp','Plp1','Mog']},
    'MOSTA': {'Neural':['Sox2','Pax6','Nes','Tubb3'],
             'Cardiac':['Nkx2-5','Tnnt2','Myh6'],
             'Skeletal muscle':['Myod1','Myog','Des'],
             'Erythroid':['Gata1','Hba-a1','Hbb-bt'],
             'Endoderm / hepatic':['Afp','Alb','Foxa2','Sox17'],
             'Vascular':['Pecam1','Kdr','Emcn'],
             'Mesenchymal':['Col1a1','Col1a2','Pdgfra']},
    'HBC': {'Epithelial':['EPCAM','KRT8','KRT18','KRT19'],
            'Immune':['PTPRC','CD3D','CD3E','CD74','MS4A1','LST1'],
            'Stromal':['COL1A1','COL1A2','DCN','LUM'],
            'Vascular':['PECAM1','VWF','KDR'],
            'Myoepithelial':['ACTA2','TAGLN','KRT5','KRT14'],
            'Proliferation':['MKI67','TOP2A','PCNA']},
}


def decode(a):
    return np.array([x.decode() if isinstance(x,bytes) else str(x) for x in a])


def index(h):
    key = h.attrs.get('_index','_index')
    if isinstance(key,bytes): key=key.decode()
    return decode(h[key][:])


def matrix(node):
    if isinstance(node,h5py.Dataset): return sparse.csr_matrix(node[:],dtype=np.float64)
    kind = node.attrs.get('encoding-type','csr_matrix')
    if isinstance(kind,bytes): kind=kind.decode()
    cls = sparse.csc_matrix if kind=='csc_matrix' else sparse.csr_matrix
    return cls((node['data'][:],node['indices'][:],node['indptr'][:]),
               shape=tuple(node.attrs['shape'])).tocsr().astype(np.float64)


def column(node):
    if isinstance(node,h5py.Dataset):
        # AnnData <=0.7 stores category codes in a dataset with an HDF5 reference.
        if 'categories' in node.attrs:
            cats=decode(node.file[node.attrs['categories']][:]); codes=node[:]
            return np.array([cats[int(c)] if c>=0 else 'Unannotated' for c in codes])
        return decode(node[:])
    cats=decode(node['categories'][:]); codes=node['codes'][:]
    return np.array([cats[c] if c>=0 else 'Unannotated' for c in codes])


def read_10x(path):
    with h5py.File(path,'r') as h:
        m=h['matrix']
        x=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),
                            shape=tuple(m['shape'][:])).T.tocsr().astype(np.float64)
        return x,decode(m['features/name'][:]),decode(m['barcodes'][:])


def align(source,target):
    assert len(set(source))==len(source), 'Duplicate input barcodes'
    pos=pd.Index(source).get_indexer(target)
    assert (pos>=0).all(), 'Missing predicted barcodes in input data'
    return pos


def load(family,name,cfg,pred_path):
    pred=pd.read_csv(pred_path,dtype={'spot':str})
    obs=pred.spot.to_numpy(); assert len(set(obs))==len(obs)
    labels=pred.hgb_st_cluster.to_numpy(dtype=int)
    path=Path(cfg['data']['path']); expression_path=path
    layer='X'; kind='counts'
    if path.is_dir():
        expression_path=path/'filtered_feature_bc_matrix.h5'
        x,genes,barcodes=read_10x(expression_path)
        x=x[align(barcodes,obs)]
        meta=pd.read_csv(path/'metadata.tsv',sep='\t',index_col=0)
        meta=meta.loc[obs]
        truth=meta[cfg['data']['label_key']].fillna('Unannotated').astype(str).to_numpy()
        if {'scaled_x','scaled_y'}<=set(meta):
            xy=meta[['scaled_x','scaled_y']].to_numpy(float)
        else:
            xy=meta[['array_col','array_row']].to_numpy(float)
            xy[:,1]*=np.sqrt(3)  # Visium hex lattice: columns advance by two.
        layer='matrix'
    else:
        with h5py.File(path,'r') as h:
            pos=align(index(h['obs']),obs)
            xy=matrix(h['obsm/spatial']).toarray()[pos,:2]
            key='ground_truth' if family=='DLPFC' else cfg['data']['label_key']
            truth=column(h['obs'][key])[pos]
            if family=='DLPFC':
                expression_path=RAW_ROOT/'DLPFC'/name/'filtered_feature_bc_matrix.h5'
                x,genes,barcodes=read_10x(expression_path)
                x=x[align(barcodes,obs)]; layer='matrix'
            else:
                layer='layers/count' if family=='MOSTA' else 'X'
                x=matrix(h[layer])[pos]; genes=index(h['var'])
    if family=='mPFC':
        truth=np.array([{'1':'L1','2':'L2/3','3':'L5','4':'L6'}.get(v,v) for v in truth])
    if family=='HPR': kind='supplied_noninteger_assay_expression'
    assert x.shape==(len(obs),len(genes)) and np.isfinite(x.data).all() and (x.data>=0).all()
    assert np.isfinite(xy).all()
    if kind=='counts': assert np.allclose(x.data,np.round(x.data),atol=1e-5), 'Expected counts'
    n_assayed=len(genes)
    # Sum duplicate gene symbols instead of silently dropping transcripts/features.
    unique,codes=np.unique(genes,return_inverse=True)
    if len(unique)!=len(genes):
        projector=sparse.csr_matrix((np.ones(len(genes)),(np.arange(len(genes)),codes)),
                                    shape=(len(genes),len(unique)))
        x=(x@projector).tocsr(); genes=unique
    x.eliminate_zeros()
    library=np.asarray(x.sum(axis=1)).ravel()
    assert (library>0).all(), 'Zero-library spots require explicit exclusion policy'
    if kind=='counts':
        linear=(sparse.diags(1e4/library)@x).tocsr()
        normalization='library-size 10000 then log1p; before gene filtering'
    else:
        linear=x.copy()
        normalization='log1p of supplied noninteger assay expression; no additional library normalization; upstream scaling unknown'
    log=linear.copy(); log.data=np.log1p(log.data)
    detectable=np.asarray((x>0).sum(axis=0)).ravel()
    minimum=max(3,int(math.ceil(.005*len(obs))))
    keep=detectable>=minimum
    provenance={'family':family,'section':name,'prediction_path':str(pred_path),
        'prediction_sha256':hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        'input_path':str(path),'expression_path':str(expression_path),'expression_layer':layer,
        'expression_kind':kind,'normalization':normalization,'n_spots':len(obs),
        'n_input_features':n_assayed,'n_unique_symbols':len(genes),'n_genes_tested':int(keep.sum()),
        'min_detected_spots':minimum,'n_clusters':len(np.unique(labels)),
        'marker_test':'two-sided Welch on log expression; BH over all tested cluster-gene pairs',
        'spatial_test':'Moran I; symmetric binary 6NN; one-sided normal approximation; BH over tested genes',
        'model_representation':cfg['ball_representation']['mode'],
        'hierarchy_weight':cfg.get('hierarchical_consensus',{}).get('hierarchy_weight'),
        'note':'Reference names only annotate frozen clusters post hoc; statistics use predicted clusters; no independent/selection-adjusted validation.'}
    return log[:,keep],linear[:,keep],genes[keep],obs,xy,truth,labels,provenance


def annotation_map(labels,truth):
    clusters=np.unique(labels)
    names=sorted(set(truth)-{'Unannotated','Not annotated','Not_annotated','nan','NA','None'})
    tab=np.array([[np.sum((labels==c)&(truth==s)) for c in clusters] for s in names])
    rows,cols=linear_sum_assignment(-tab)
    mapping={int(clusters[j]):names[i] for i,j in zip(rows,cols) if tab[i,j]>0}
    records=[]
    for c in clusters:
        values,counts=np.unique(truth[labels==c],return_counts=True)
        records.append({'cluster':int(c),'annotation':mapping.get(int(c),'Unmatched'),
                        'n_spots':int((labels==c).sum()),
                        'majority_reference':values[counts.argmax()],
                        'majority_fraction':float(counts.max()/counts.sum())})
    return pd.DataFrame(records)


def moran(log,xy,genes):
    n=len(xy); ids=NearestNeighbors(n_neighbors=7).fit(xy).kneighbors(xy,return_distance=False)
    edges=[(i,int(j)) for i,js in enumerate(ids) for j in js if j!=i][:]
    w=sparse.csr_matrix((np.ones(len(edges)),tuple(zip(*edges))),shape=(n,n))
    w=w.maximum(w.T); w.setdiag(0); w.eliminate_zeros(); w.data[:]=1
    s0=float(w.sum()); d=np.asarray(w.sum(1)).ravel()
    s1=float((w+w.T).power(2).sum()/2); s2=float(np.square(2*d).sum())
    expected=-1/(n-1)
    var=(n*n*s1-n*s2+3*s0*s0)/((n*n-1)*s0*s0)-expected*expected
    values=[]
    for start in range(0,log.shape[1],256):
        z=log[:,start:start+256].toarray(); z-=z.mean(0)
        denom=np.square(z).sum(0)
        v=n/s0*np.sum(z*(w@z),axis=0)/np.maximum(denom,1e-16)
        v[denom==0]=expected; values.extend(v)
    values=np.array(values); p=norm.sf((values-expected)/np.sqrt(max(var,1e-16)))
    q=multipletests(p,method='fdr_bh')[1]
    return pd.DataFrame({'gene':genes,'moran_i':values,'moran_p_normal':p,'moran_q_bh':q,
                         'svg_pass':(values>.1)&(q<.05)})


def moments(x):
    m=np.asarray(x.mean(0)).ravel(); m2=np.asarray(x.power(2).mean(0)).ravel()
    v=np.maximum(m2-m*m,0)*x.shape[0]/max(x.shape[0]-1,1)
    pct=np.asarray((x>0).mean(0)).ravel()
    return m,v,pct


def de_stats(log,linear,genes,labels,annotations,svg):
    frames=[]
    for row in annotations.itertuples():
        inside=labels==row.cluster; ni=int(inside.sum()); no=len(labels)-ni
        mi,vi,pi=moments(log[inside]); mo,vo,po=moments(log[~inside])
        a=vi/ni; b=vo/no; se=np.sqrt(np.maximum(a+b,1e-30))
        df=np.square(a+b)/np.maximum(a*a/max(ni-1,1)+b*b/max(no-1,1),1e-30)
        statistic=(mi-mo)/se
        p=2*t.sf(np.abs(statistic),np.maximum(df,1))
        p=np.nan_to_num(p,nan=1.,posinf=1.,neginf=1.)
        if min(ni,no)<5: p[:]=1
        li=np.asarray(linear[inside].mean(0)).ravel(); lo=np.asarray(linear[~inside].mean(0)).ravel()
        fc=np.log2((li+.1)/(lo+.1))
        frames.append(pd.DataFrame({'cluster':row.cluster,'annotation':row.annotation,'gene':genes,
            'n_in':ni,'n_out':no,'mean_log_in':mi,'mean_log_out':mo,'delta_mean_log':mi-mo,
            'mean_linear_in':li,'mean_linear_out':lo,'log2fc':fc,'pct_in':pi,'pct_out':po,
            'pct_difference':pi-po,'welch_t':statistic,'p_welch':p}))
    de=pd.concat(frames,ignore_index=True)
    de['q_bh_all_cluster_gene_pairs']=multipletests(de.p_welch,method='fdr_bh')[1]
    de['marker_pass']=(de.q_bh_all_cluster_gene_pairs<.05)&(de.log2fc>.25)&(de.pct_in>=.1)&(de.pct_difference>=.05)&(de.n_in>=5)
    de=de.merge(svg,on='gene',how='left',validate='many_to_one')
    de['marker_svg_pass']=de.marker_pass&de.svg_pass
    # A simple, fixed effect-size score; nominal p-values never choose the panel.
    de['ranking_score']=np.maximum(de.log2fc,0)*np.maximum(de.pct_difference,0)
    return de


def pretty(x):
    x=str(x).replace('Layer','L').replace('Tumor_edge_','Edge ').replace('_',' ')
    return x


def order_rows(annotations,family):
    def key(row):
        s=pretty(row.annotation)
        if family in {'DLPFC','mPFC','STARmap'}:
            names=['L1','L2','L2/3','L3','L4','L5','L6','WM','CC','HPC']
            return (names.index(s) if s in names else 99,s,row.cluster)
        return (0,s,row.cluster)
    return sorted(annotations.itertuples(),key=key)


def select_markers(de,ordered,k=2):
    selected=[]; used=set()
    for row in ordered:
        sub=de[(de.cluster==row.cluster)&de.marker_svg_pass].sort_values(
            ['ranking_score','moran_i','gene'],ascending=[False,False,True])
        added=0
        for r in sub.itertuples():
            if r.gene in used: continue
            selected.append({'cluster':row.cluster,'annotation':row.annotation,'gene':r.gene,
                'ranking_score':r.ranking_score,'log2fc':r.log2fc,'pct_difference':r.pct_difference,
                'moran_i':r.moran_i,'q_bh':r.q_bh_all_cluster_gene_pairs})
            used.add(r.gene); added+=1
            if added==k: break
    return pd.DataFrame(selected)


def savefig(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=190,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)


def heatmap(log,genes,labels,ordered,columns,path,title,group_key='cluster'):
    if columns.empty: return
    cols=pd.Index(genes).get_indexer(columns.gene)
    assert (cols>=0).all()
    means=np.array([np.asarray(log[labels==r.cluster][:,cols].mean(0)).ravel() for r in ordered])
    minimum=means.min(0); span=means.max(0)-minimum
    scaled=(means-minimum)/np.maximum(span,1e-12)
    # Preserve one row per predicted cluster even when two map to similar anatomy.
    fig,ax=plt.subplots(figsize=(max(10,.40*len(cols)+3.3),max(3.8,.25*len(ordered)+1.9)))
    im=ax.imshow(scaled,cmap='Blues',vmin=0,vmax=1,aspect='auto',interpolation='none')
    ax.set_xticks(range(len(cols)),columns.gene,rotation=62,ha='right',fontstyle='italic',fontsize=9)
    ax.set_yticks(range(len(ordered)),[f'C{r.cluster} | {pretty(r.annotation)}' for r in ordered],fontsize=8.5)
    ax.set_ylabel('HGB-ST domain (reference-matched name)')
    ax.set_xlabel('Gene')
    title_gap=.9 if group_key!='cluster' else .25
    fig.suptitle(title,y=1+title_gap/fig.get_figheight(),fontsize=13,fontweight='bold')
    groups=columns[group_key].to_numpy(); start=0
    for end in range(1,len(cols)+1):
        if end==len(cols) or groups[end]!=groups[start]:
            left,right=start-.43,end-.57
            ax.plot([left,left,right,right],[1.015,1.045,1.045,1.015],
                    transform=ax.get_xaxis_transform(),clip_on=False,color='#4b4b4b',lw=1)
            label=(f'C{groups[start]}' if group_key=='cluster' else str(groups[start]))
            ax.text((left+right)/2,1.06,label,transform=ax.get_xaxis_transform(),
                    ha='center',va='bottom',fontsize=8,
                    rotation=25 if group_key!='cluster' else 0)
            if end<len(cols): ax.axvline(end-.5,color='#737373',lw=.7)
            start=end
    ax.set_xticks(np.arange(-.5,len(cols),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(ordered),1),minor=True)
    ax.grid(which='minor',color='white',linewidth=.25); ax.tick_params(which='minor',length=0)
    cbar=fig.colorbar(im,ax=ax,pad=.025,fraction=.02,ticks=[0,.5,1])
    cbar.set_label('Gene-wise scaled mean log expression')
    savefig(fig,path)
    pd.DataFrame(means,index=[f'C{r.cluster}|{r.annotation}' for r in ordered],columns=columns.gene).to_csv(
        path.with_name(path.name+'_unscaled_means.csv'))


def spatial_plot(log,genes,labels,xy,ordered,selected,path,title):
    # One marker per domain, shown in annotation order; remaining domains stay in full tables.
    chosen=selected.drop_duplicates('cluster').head(8) if len(selected) else selected
    n=len(chosen)+1; ncols=3; nrows=math.ceil(n/ncols)
    fig,axs=plt.subplots(nrows,ncols,figsize=(12,3.65*nrows),squeeze=False)
    size=float(np.clip(18000/len(labels),2,16))
    cmap={r.cluster:PALETTE[i%len(PALETTE)] for i,r in enumerate(ordered)}
    if len(ordered)>len(PALETTE):
        cmap={r.cluster:matplotlib.colors.to_hex(plt.get_cmap('gist_ncar')((i+.5)/len(ordered))) for i,r in enumerate(ordered)}
    # Colors in this panel only identify predicted clusters, not expression levels.
    ax=axs.flat[0]; ax.scatter(xy[:,0],xy[:,1],c=[cmap[c] for c in labels],s=size,linewidths=0)
    ax.set_title('HGB-ST domains',fontsize=11)
    for ax,(_,r) in zip(list(axs.flat)[1:],chosen.iterrows()):
        vals=log[:,np.flatnonzero(genes==r.gene)[0]].toarray().ravel()
        vmax=float(np.quantile(vals,.99)); vmax=max(vmax,float(vals.max())*.1,1e-6)
        order=np.argsort(vals)
        im=ax.scatter(xy[order,0],xy[order,1],c=vals[order],cmap='Blues',s=size,linewidths=0,vmin=0,vmax=vmax)
        ax.set_title(f'{r.gene}  |  C{r.cluster}: {pretty(r.annotation)}',fontsize=10)
        cb=fig.colorbar(im,ax=ax,fraction=.027,pad=.015,shrink=.65)
        cb.ax.tick_params(labelsize=8)
    for i,ax in enumerate(axs.flat):
        ax.set_aspect('equal'); ax.set_axis_off()
        if i<n: ax.invert_yaxis()
    fig.suptitle(title,fontsize=15,y=.998)
    fig.text(.5,.007,'Unsmoothed log expression; each gene has its own scale (99th-percentile display cap).',ha='center',fontsize=9,color='#555')
    fig.tight_layout(rect=(0,.025,1,.97)); savefig(fig,path)
    chosen.to_csv(path.with_name('spatial_panel_genes.csv'),index=False)


def curated_columns(family,genes):
    upper={g.upper():g for g in genes}; rows=[]
    for group,gs in PANELS[family].items():
        for gene in gs:
            rows.append({'group':group,'requested_gene':gene,'gene':upper.get(gene.upper(),gene),
                         'available_tested':gene.upper() in upper})
    return pd.DataFrame(rows)


def run_one(spec,force=False):
    family,name,config_path,cfg=spec; folder=OUT/family/name
    if (folder/'summary.json').exists() and not force:
        print('CACHED',family,name,flush=True); return
    folder.mkdir(parents=True,exist_ok=True); start=time.time()
    print('START',family,name,flush=True)
    pred_path=config_path.parent/'spot_clusters.csv'
    log,linear,genes,obs,xy,truth,labels,provenance=load(family,name,cfg,pred_path)
    provenance['config_path']=str(config_path)
    provenance['config_sha256']=hashlib.sha256(config_path.read_bytes()).hexdigest()
    (folder/'provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf-8')
    annotations=annotation_map(labels,truth); ordered=order_rows(annotations,family)
    annotations.to_csv(folder/'cluster_annotation_map.csv',index=False)
    pd.DataFrame({'spot':obs,'cluster':labels,'reference':truth,'x':xy[:,0],'y':xy[:,1]}).to_csv(folder/'aligned_spots.csv.gz',index=False)
    svg=moran(log,xy,genes); svg.to_csv(folder/'spatial_gene_statistics.csv',index=False)
    de=de_stats(log,linear,genes,labels,annotations,svg)
    de.to_csv(folder/'all_cluster_gene_statistics.csv.gz',index=False,float_format='%.8g')
    passing=de[de.marker_pass].sort_values(['cluster','ranking_score'],ascending=[True,False])
    passing.to_csv(folder/'significant_candidate_markers.csv.gz',index=False,float_format='%.8g')
    top=de[de.marker_svg_pass].sort_values(['cluster','ranking_score'],ascending=[True,False]).groupby('cluster',sort=False).head(20)
    top.to_csv(folder/'top20_marker_svg_per_domain.csv',index=False,float_format='%.8g')
    selected=select_markers(de,ordered); selected.to_csv(folder/'heatmap_selected_genes.csv',index=False)
    # All domains remain visible; large panels are split only by displayed columns.
    pages=max(1,math.ceil(len(ordered)/18))
    for page in range(pages):
        domain_ids=[r.cluster for r in ordered[page*18:(page+1)*18]]
        local=selected[selected.cluster.isin(domain_ids)]
        suffix=f'_{page+1}' if pages>1 else ''
        heatmap(log,genes,labels,ordered,local,folder/f'marker_svg_heatmap{suffix}',
                f'{family} {name} — domain-associated marker–SVG candidates')
    panel=curated_columns(family,genes); panel.to_csv(folder/'curated_panel_availability.csv',index=False)
    if panel.available_tested.any():
        heatmap(log,genes,labels,ordered,panel[panel.available_tested],folder/'curated_marker_heatmap',
                f'{family} {name} — fixed contextual marker panel',group_key='group')
    spatial_plot(log,genes,labels,xy,ordered,selected,folder/'spatial_marker_examples',f'{family} {name}')
    summary={**provenance,'n_svg':int(svg.svg_pass.sum()),
        'n_marker_pairs':int(de.marker_pass.sum()),'n_marker_svg_pairs':int(de.marker_svg_pass.sum()),
        'n_domains_with_marker_svg':int(de.loc[de.marker_svg_pass,'cluster'].nunique()),
        'n_plot_genes':len(selected),'n_curated_available':int(panel.available_tested.sum()),
        'elapsed_seconds':round(time.time()-start,2),'output_dir':str(folder)}
    assert hashlib.sha256(pred_path.read_bytes()).hexdigest()==provenance['prediction_sha256']
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('DONE',family,name,provenance['n_genes_tested'],'genes;',summary['n_domains_with_marker_svg'],
          '/',provenance['n_clusters'],'domains with marker-SVG;',summary['elapsed_seconds'],'sec',flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--families',nargs='*'); parser.add_argument('--force',action='store_true')
    args=parser.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    for spec in specs():
        if not args.families or spec[0] in args.families: run_one(spec,args.force)


if __name__=='__main__': main()
