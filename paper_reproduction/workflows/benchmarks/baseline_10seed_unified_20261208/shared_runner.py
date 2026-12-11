"""Ten genuine seeded evaluations of the manuscript's shared/compatible baselines.

Only new benchmark directories are written. Existing PCA50 inputs, original
method-specific hyperparameters, and seed-0-selected resolutions are frozen.
"""
from __future__ import annotations

import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['NUMEXPR_NUM_THREADS']='2'

import argparse
import gc
import hashlib
import json
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors,radius_neighbors_graph
from sklearn.preprocessing import normalize

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.external_official_20260811.common import load_external,DEFAULT_MANIFEST
from benchmarks.baseline_10seed_unified_20261208.shared_mclust_policy import POLICY as MCLUST_POLICY

OUT=ROOT/'results/baseline_10seed_unified_20261208/shared'
DATASETS=('Human_Breast_Cancer','Mouse_Brain_Anterior','MOSTA_E9.5_E1S1','STARmap_visual_cortex')
METHODS=('Leiden','UTAG','BANKSY','MENDER')
SEEDS=tuple(range(10))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
def canonical(dataset):return 'Mouse_Brain_Anterior_K52' if dataset=='Mouse_Brain_Anterior' else dataset


def atomic_csv(frame,path):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    frame.to_csv(temporary,index=False);os.replace(temporary,path)


def refresh_runs():
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT/'runs').glob('*/*/seed_*/metrics.json'))]
    if rows:atomic_csv(pd.DataFrame(rows),OUT/'runs.csv')


def source_root(dataset):
    return ROOT/('results/mouse_brain_anterior_52_20260812' if dataset=='Mouse_Brain_Anterior'
                 else 'results/external_official_benchmark_20260811')


def graph(features,k=15):
    distances,indices=NearestNeighbors(n_neighbors=min(k+1,len(features))).fit(features).kneighbors(features)
    distances,indices=distances[:,1:],indices[:,1:]
    sigma=max(float(np.median(distances)),1e-8)
    weights=np.exp(-.5*np.square(distances/sigma))
    adjacency=sparse.coo_matrix((weights.ravel(),(np.repeat(np.arange(len(features)),indices.shape[1]),indices.ravel())),shape=(len(features),len(features))).tocsr()
    adjacency=adjacency.maximum(adjacency.T).tocoo();keep=adjacency.row<adjacency.col
    out=ig.Graph(n=len(features),edges=list(zip(adjacency.row[keep].tolist(),adjacency.col[keep].tolist())),directed=False)
    out.es['weight']=adjacency.data[keep].astype(float).tolist()
    return out


def partition(g,resolution,seed):
    return np.asarray(leidenalg.find_partition(g,leidenalg.RBConfigurationVertexPartition,
                      weights='weight',resolution_parameter=float(resolution),seed=int(seed),n_iterations=2).membership,dtype=np.int64)


def load_input(dataset):
    dest=OUT/'inputs'/dataset;dest.mkdir(parents=True,exist_ok=True)
    cache=dest/'frozen_input.npz';base=source_root(dataset)
    pca_path=base/'r_inputs'/dataset/'pca50.csv.gz'
    metadata_path=base/'r_inputs'/dataset/'metadata.csv'
    if cache.exists():
        x=np.load(cache,allow_pickle=False)
        return {k:x[k] for k in x.files},json.loads((dest/'provenance.json').read_text(encoding='utf-8'))
    manifest=ROOT/'benchmarks/mouse_brain_52_20260812/manifest.yaml' if dataset=='Mouse_Brain_Anterior' else DEFAULT_MANIFEST
    loaded=load_external(dataset,manifest)
    meta=pd.read_csv(metadata_path,dtype={'spot':str})
    assert np.array_equal(meta.spot.to_numpy(),loaded.obs_names.astype(str))
    assert adjusted_rand_score(meta.ground,loaded.truth)==1.0
    frozen_pca=pd.read_csv(pca_path).to_numpy(dtype=np.float32)
    assert frozen_pca.shape==loaded.pca.shape and np.isfinite(frozen_pca).all()
    arrays={'expression':np.asarray(loaded.expression,dtype=np.float32),
            'pca':frozen_pca,'spatial':np.asarray(loaded.spatial,dtype=np.float32),
            'spatial_scaled':np.asarray(loaded.spatial_scaled,dtype=np.float32),
            'truth':np.asarray(loaded.truth,dtype=np.int64),'spots':loaded.obs_names.astype(str),
            'target_k':np.array(loaded.n_clusters,dtype=np.int64)}
    np.savez(cache,**arrays)
    provenance={'dataset':canonical(dataset),'source_dataset':dataset,'preprocessing_seed':0,
                'preprocessing':'Original frozen external-benchmark normalization/gene-selection; PCA50 copied from existing R inputs, not recomputed as the input used by the methods.',
                'preprocessing_parameters':{'n_components':50,'spatial_neighbors':6,'diffusion_steps':0,'normalize_counts':'auto','max_input_genes':3000,'seed':0},
                'pca_source':rel(pca_path),'pca_source_sha256':sha(pca_path),
                'metadata_source':rel(metadata_path),'metadata_source_sha256':sha(metadata_path),
                'frozen_preprocessing_source':rel(ROOT/'reproductions/HGB-ST_GWEP_before_round1_20260809_110100/HGB_ST/preprocessing/preprocess.py'),
                'new_input_cache':rel(cache),'new_input_cache_sha256':sha(cache),
                'recomputed_vs_saved_pca_max_abs_difference':float(np.max(np.abs(loaded.pca-frozen_pca))),
                'truth_class_count':int(loaded.n_clusters),'n_spots':len(loaded.truth),
                'expression_shape':list(loaded.expression.shape)}
    write_json(dest/'provenance.json',provenance)
    del loaded;gc.collect()
    return arrays,provenance


def method_profile(dataset,method,provenance):
    base=source_root(dataset);old=base/'predictions'/method/f'{dataset}.json'
    meta=json.loads(old.read_text(encoding='utf-8'))
    native=(base/'native_mclust_results/predictions'/method/f'{dataset}.csv') if method=='BANKSY' else base/'predictions'/method/f'{dataset}.csv'
    params={'expression_graph_neighbors':15,'leiden_iterations':2}
    if method=='Leiden':params.update(resolution=float(meta['resolution']))
    elif method=='UTAG':params.update(max_dist=float(meta['max_dist']),resolution=float(meta['resolution']),pca_dims=50,pca_solver='randomized',radius_include_self=True)
    elif method=='BANKSY':params={'lambda':.2,'k_geom':6,'max_m':0,'pca_dims':20,'pca_solver':'randomized','cluster_backend':'native R mclust 6.1.3 EEE','mclust_model':'EEE','geometric_neighbors':'Original kneighbors(X=None,n_neighbors=7)[:,1:] rule retained exactly'}
    else:params.update(cell_state_resolution=float(meta['cell_state_resolution']),final_resolution=float(meta['final_resolution']),n_scales=3,nn_para=6,context_pca_dimension_cap=50,context_pca_solver='auto',geometric_neighbors='Original kneighbors(X=None,n_neighbors=7)[:,1:] rule retained exactly')
    profile={'dataset':canonical(dataset),'source_dataset':dataset,'method':method,'implementation':method if method=='Leiden' else method+'-compatible (same manuscript implementation)',
             'parameters':params,'original_parameter_record':rel(old),'original_parameter_record_sha256':sha(old),
             'original_seed0_prediction':rel(native),'original_seed0_prediction_sha256':sha(native),
             'input_cache':provenance['new_input_cache'],'input_cache_sha256':provenance['new_input_cache_sha256'],
             'shared_preprocessing_seed':0,'algorithm_seeds':list(SEEDS),
             'resolution_protocol':'Original seed-0-selected resolution frozen; no target-K resolution search for the new seeds.',
             'target_K_protocol':'Known K is an input; actual predicted K is recorded without forced merging/splitting.',
             'seed_usage':'Leiden and method-specific PCA/context generation use the algorithm seed; BANKSY native mclust uses that same seed.',
             'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'igraph':ig.__version__}
    if method=='BANKSY':profile['numerical_failure_policy']=MCLUST_POLICY
    dest=OUT/'profiles';dest.mkdir(exist_ok=True);write_json(dest/f'{method}__{dataset}.json',profile)
    return profile


def score_saved(dataset,method,seed,data,run,profile,runtime,extra):
    frame=pd.read_csv(run/'predictions.csv',dtype={'spot':str})
    assert frame.spot.is_unique and set(frame.spot)==set(data['spots'])
    labels=frame.set_index('spot').loc[data['spots'],'prediction'].to_numpy(int)
    truth=data['truth'];prior=pd.read_csv(ROOT/profile['original_seed0_prediction'],dtype={'spot':str})
    old=prior.set_index('spot').loc[data['spots'],'prediction'].to_numpy(int)
    row={'dataset':canonical(dataset),'source_dataset':dataset,'method':method,'seed':int(seed),'status':'completed',
         'n_spots':len(labels),'target_k':int(data['target_k']),'predicted_k':int(np.unique(labels).size),
         'ARI':float(adjusted_rand_score(truth,labels)),
         'NMI':float(normalized_mutual_info_score(truth,labels,average_method='arithmetic')),
         'runtime_seconds':float(runtime),'prediction_path':rel(run/'predictions.csv'),
         'prediction_sha256':sha(run/'predictions.csv'),'configuration_path':rel(run/'config.json'),
         'config_path':rel(run/'config.json'),'reuse_provenance':'fresh seeded fit; original prediction used only for seed0 equivalence audit',
         'configuration_sha256':sha(run/'config.json'),'source_input_sha256':profile['input_cache_sha256'],
         'independently_scored_from_saved_unique_spot_ids':True,
         'source_seed0_partition_ARI':float(adjusted_rand_score(old,labels)) if seed==0 else None,
         'seed0_same_partition_as_old':bool(adjusted_rand_score(old,labels)>1-1e-12) if seed==0 else None,
         **extra}
    write_json(run/'metrics.json',row)
    refresh_runs()
    print(f'COMPLETE {dataset} {method} seed={seed} ARI={row["ARI"]:.6f} NMI={row["NMI"]:.6f} K={row["predicted_k"]}',flush=True)
    return row


def prepare_deterministic(data,profiles):
    xy=data['spatial'];expr=data['expression'];scaled=data['spatial_scaled'];n=len(xy)
    radius=profiles['UTAG']['parameters']['max_dist']
    adjacency=radius_neighbors_graph(xy,radius=radius,mode='connectivity',include_self=True)
    transformed=np.asarray(normalize(adjacency,axis=1,norm='l1')@expr,dtype=np.float32)
    distances,indices=NearestNeighbors(n_neighbors=7).fit(scaled).kneighbors()
    distances,indices=distances[:,1:],indices[:,1:]
    sigma=np.maximum(distances[:,-1:],1e-8);weights=np.exp(-.5*np.square(distances/sigma)).astype(np.float32)
    weights/=np.maximum(weights.sum(axis=1,keepdims=True),1e-8)
    neigh=sparse.coo_matrix((weights.ravel(),(np.repeat(np.arange(n),6),indices.ravel())),shape=(n,n)).tocsr()
    neighbor_expression=np.asarray(neigh@expr,dtype=np.float32)
    def zs(x):return np.nan_to_num((x-x.mean(axis=0,keepdims=True))/np.maximum(x.std(axis=0,keepdims=True),1e-8)).astype(np.float32)
    banksy_matrix=np.concatenate([np.sqrt(.8)*zs(expr),np.sqrt(.2)*zs(neighbor_expression)],axis=1)
    indices2=NearestNeighbors(n_neighbors=min(7,n)).fit(scaled).kneighbors(return_distance=False)[:,1:]
    adj=sparse.coo_matrix((np.ones(n*indices2.shape[1],dtype=np.float32),(np.repeat(np.arange(n),indices2.shape[1]),indices2.ravel())),shape=(n,n)).tocsr()
    adj=adj.maximum(adj.T);adj.setdiag(1.0);adj.data[:]=1.0
    reaches=[];reach=sparse.identity(n,dtype=np.float32,format='csr')
    for _ in range(3):
        reach=(reach@adj).tocsr();reach.data[:]=1.0;reach.eliminate_zeros();reaches.append(reach.copy())
    return graph(data['pca']),transformed,banksy_matrix,reaches


def run_dataset(dataset):
    data,provenance=load_input(dataset)
    profiles={m:method_profile(dataset,m,provenance) for m in METHODS}
    expr_graph,utag_matrix,banksy_matrix,reaches=prepare_deterministic(data,profiles)
    bank_jobs=[]
    for method in METHODS:
        profile=profiles[method]
        for seed in SEEDS:
            run=OUT/'runs'/method/dataset/f'seed_{seed}';run.mkdir(parents=True,exist_ok=True)
            cfg={'profile':profile,'algorithm_seed':seed}
            write_json(run/'config.json',cfg)
            if (run/'metrics.json').exists():
                existing=json.loads((run/'metrics.json').read_text(encoding='utf-8'))
                assert existing['configuration_sha256']==sha(run/'config.json')
                continue
            np.random.seed(seed);random.seed(seed);started=time.perf_counter();extra={}
            if method=='Leiden':labels=partition(expr_graph,profile['parameters']['resolution'],seed)
            elif method=='UTAG':
                embedding=PCA(n_components=min(50,utag_matrix.shape[0]-1,utag_matrix.shape[1]-1),svd_solver='randomized',random_state=seed).fit_transform(utag_matrix)
                np.save(run/'embedding.npy',embedding.astype(np.float32))
                labels=partition(graph(embedding),profile['parameters']['resolution'],seed)
            elif method=='MENDER':
                states=partition(expr_graph,profile['parameters']['cell_state_resolution'],seed);state_k=int(np.unique(states).size)
                onehot=sparse.csr_matrix((np.ones(len(states),dtype=np.float32),(np.arange(len(states)),states)),shape=(len(states),state_k))
                prev=np.zeros((len(states),state_k),dtype=np.float32);rings=[]
                for reach in reaches:
                    cumulative=(reach@onehot).toarray().astype(np.float32,copy=False)
                    rings.append(np.maximum(cumulative-prev,0.0));prev=cumulative
                representation=np.concatenate(rings,axis=1)
                normalized=np.log1p(representation/np.maximum(representation.sum(axis=1,keepdims=True),1.0)*1e4).astype(np.float32)
                dims=min(50,normalized.shape[0]-1,normalized.shape[1]);pca=PCA(n_components=dims,random_state=seed)
                context=pca.fit_transform(normalized)
                labels=partition(graph(context),profile['parameters']['final_resolution'],seed)
                np.save(run/'cell_states.npy',states);np.save(run/'representation.npy',representation);np.save(run/'context_pca.npy',context)
                extra={'cell_state_k':state_k,'context_pca_dims':dims,'context_pca_solver_used':pca._fit_svd_solver}
            else:
                embedding=PCA(n_components=min(20,banksy_matrix.shape[0]-1,banksy_matrix.shape[1]-1),svd_solver='randomized',random_state=seed).fit_transform(banksy_matrix)
                np.save(run/'embedding.npy',embedding.astype(np.float32))
                np.savetxt(run/'embedding.csv',embedding,delimiter=',',fmt='%.17g')
                write_json(run/'representation_runtime.json',{'runtime_seconds':time.perf_counter()-started})
                bank_jobs.append({'dataset':dataset,'seed':seed,'target_k':int(data['target_k']),
                                  'input':rel(run/'embedding.csv'),'output':rel(run/'native_mclust.csv')})
                print(f'BANKSY representation {dataset} seed={seed}',flush=True)
                continue
            pd.DataFrame({'spot':data['spots'],'ground':data['truth'],'prediction':labels}).to_csv(run/'predictions.csv',index=False)
            score_saved(dataset,method,seed,data,run,profile,time.perf_counter()-started,extra)
    del data,expr_graph,utag_matrix,banksy_matrix,reaches;gc.collect()
    return bank_jobs


def run_native_bank(jobs):
    if not jobs:return
    jobs_path=OUT/'banksy_native_jobs.csv';pd.DataFrame(jobs).to_csv(jobs_path,index=False)
    prefix=ROOT/'.venvs/dlpfc_r44';env=os.environ.copy()
    env.update(R_HOME=str(prefix/'lib/R').replace('\\','/'),R_LIBS=str(prefix/'lib/R/library').replace('\\','/'),
               R_DEFAULT_PACKAGES='NULL',R_ENABLE_JIT='0',LANG='English_United States.utf8',LC_ALL='English_United States.utf8')
    env['PATH']=';'.join(str(prefix/x) for x in ['Library/bin','Library/mingw-w64/bin','lib/R/bin/x64','Scripts',''])+';'+env['PATH']
    cmd=[str(prefix/'Scripts/Rscript.exe'),'--vanilla','benchmarks/baseline_10seed_unified_20261208/shared_mclust.R',rel(jobs_path)]
    with (OUT/'banksy_native.log').open('a',encoding='utf-8') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        for line in proc.stdout:
            print(line.rstrip(),flush=True);log.write(line);log.flush()
        if proc.wait()!=0:raise RuntimeError('Native BANKSY mclust batch failed; see banksy_native.log')
    for dataset in DATASETS:
        data,prov=load_input(dataset);profile=method_profile(dataset,'BANKSY',prov)
        for seed in SEEDS:
            run=OUT/'runs/BANKSY'/dataset/f'seed_{seed}'
            if (run/'metrics.json').exists():continue
            native=pd.read_csv(run/'native_mclust.csv');assert len(native)==len(data['spots'])
            pd.DataFrame({'spot':data['spots'],'ground':data['truth'],'prediction':native.prediction.to_numpy(int)}).to_csv(run/'predictions.csv',index=False)
            cost=json.loads((run/'representation_runtime.json').read_text())['runtime_seconds']+float(native.native_runtime_seconds.iloc[0])
            score_saved(dataset,'BANKSY',seed,data,run,profile,cost,{'mclust_version':'6.1.3','mclust_model':'EEE','native_runtime_seconds':float(native.native_runtime_seconds.iloc[0])})
        del data;gc.collect()


def summarize():
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((OUT/'runs').glob('*/*/seed_*/metrics.json'))]
    frame=pd.DataFrame(rows);assert len(frame)==160,len(frame)
    assert not frame.duplicated(['method','dataset','seed']).any()
    assert frame.groupby(['method','dataset']).seed.apply(lambda x:set(x)==set(SEEDS)).all()
    atomic_csv(frame,OUT/'per_run.csv');atomic_csv(frame,OUT/'runs.csv')
    summary=frame.groupby(['dataset','method']).agg(n_seeds=('seed','size'),ARI_mean=('ARI','mean'),ARI_std=('ARI','std'),NMI_mean=('NMI','mean'),NMI_std=('NMI','std'),runtime_mean=('runtime_seconds','mean'),predicted_k_min=('predicted_k','min'),predicted_k_max=('predicted_k','max')).reset_index()
    atomic_csv(summary,OUT/'summary.csv')
    write_json(OUT/'summary.json',summary.to_dict(orient='records'))
    seed0=frame.loc[frame.seed.eq(0)].copy()
    atomic_csv(seed0,OUT/'seed0_comparison.csv')
    write_json(OUT/'seed0_manifest.json',{'protocol':'Same fixed method profiles and baseline input cache as all ten seeds; fresh seed0 fits.',
                                       'canonical_datasets':[canonical(x) for x in DATASETS],
                                       'runs':seed0.to_dict(orient='records')})
    for profile_path in (OUT/'profiles').glob('*.json'):
        profile=json.loads(profile_path.read_text(encoding='utf-8'))
        assert sha(ROOT/profile['original_parameter_record'])==profile['original_parameter_record_sha256']
        assert sha(ROOT/profile['original_seed0_prediction'])==profile['original_seed0_prediction_sha256']
    write_json(OUT/'completion.json',{'completed_runs':160,'seeds':list(SEEDS),'summary_std':'sample ddof=1','all_scored_from_saved_unique_spot_ids':True,'source_files_unchanged':True,'method_scope':list(METHODS),'dataset_scope':[canonical(x) for x in DATASETS],'zero_SD_if_any':'Computed from ten genuine fits; no copied seed results.'})
    print('PASS: all 160 genuine shared-baseline runs scored; sample mean/SD summary ready.',flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'protocol.json',{'date':'2026-12-08','methods':list(METHODS),'datasets':list(DATASETS),'seeds':list(SEEDS),
               'fixed_preprocessing_seed':0,'reason':'Preserve the already-reported fixed baseline inputs; HGB-ST has its own frozen preprocessing seed 42.',
               'resolution_selection':'Frozen original seed0 resolutions, never retuned for seeds1-9.',
               'method_implementations':'Original manuscript-compatible UTAG/BANKSY/MENDER, not newly substituted official packages.',
               'source_code_sha256':sha(Path(__file__)),'R_script_sha256':sha(Path(__file__).with_name('shared_mclust.R')),
               'maximum_BLAS_threads':2,'no_original_files_written':True})
    jobs=[]
    for dataset in DATASETS:jobs.extend(run_dataset(dataset))
    run_native_bank(jobs);summarize()


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'failure.log').write_text(traceback.format_exc(),encoding='utf-8')
        raise
