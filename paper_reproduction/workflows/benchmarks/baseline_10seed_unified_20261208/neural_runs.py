"""Full-training ten-seed repeats of the three reported neural baselines.

Original benchmark code and archived PCA50 matrices remain read-only.  Sparse
SpaGCN/GraphST implementations are reused without numerical changes. STAGATE
uses the original official runner; only loss/checkpoint recording is added.
Every seed, including seed 0, is retrained. STAGATE decoding uses native R
mclust EEE with the matching seed, not a Python substitute.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parent
OUT = ROOT / 'results/baseline_10seed_unified_20261208/neural'
PYTHON = ROOT / '.venvs/dlpfc_py311_clean/Scripts/python.exe'
R_PREFIX = ROOT / '.venvs/dlpfc_r44'
sys.path.insert(0,str(ROOT))
DATASETS = ['STARmap_visual_cortex','Human_Breast_Cancer','Mouse_Brain_Anterior','MOSTA_E9.5_E1S1']
METHODS = ['SpaGCN','GraphST','STAGATE']
DECODER_POLICY = {
 'first_attempt':'native default Mclust EEE',
 'if_invalid':'retry identical seed, G and EEE with initialization=list(subset=seq_len(nrow(x)))',
 'validity':'full finite classification and finite selected BIC',
 'acceptance':'first valid fit; no ARI/NMI comparison; no seed search; no row/feature filtering; no forced occupied-K repair',
 'default_hcModelName':'VVV','default_hcUse':'SVD','default_subset':2000,
 'warnings':'retained by attempt; initial failures preserved',
 'runtime_note':'For retries of already recorded failed jobs, runtime excludes the unrecorded original failed-default duration.',
}
SOURCE = {
 'STARmap_visual_cortex': ('results/external_official_benchmark_20260811','Other_SRT','Stereo',7),
 'Human_Breast_Cancer': ('results/external_official_benchmark_20260811','Visium','10X',20),
 'Mouse_Brain_Anterior': ('results/mouse_brain_anterior_52_20260812','Visium','10X',52),
 'MOSTA_E9.5_E1S1': ('results/external_official_benchmark_20260811','Other_SRT','Stereo',12),
}


def rel(path: Path) -> str:
 return path.resolve().relative_to(ROOT).as_posix()


def sha(path: Path) -> str:
 return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array) -> str:
 import numpy as np
 value=np.ascontiguousarray(array)
 return hashlib.sha256(value.tobytes()).hexdigest()


def json_write(path: Path,value: dict) -> None:
 temporary=path.with_suffix(path.suffix+'.tmp')
 temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
 temporary.replace(path)


def input_profile(dataset: str) -> dict:
 folder,platform,datatype,k=SOURCE[dataset]
 base=ROOT/folder/'r_inputs'/dataset
 return {'dataset':dataset,'source_pca':rel(base/'pca50.csv.gz'),
         'source_metadata':rel(base/'metadata.csv'),'platform':platform,
         'graphst_datatype':datatype,'target_k':k,
         'preprocessing':'archived shared PCA50; normalization auto; max_input_genes=3000; diffusion_steps=0; preprocessing seed=0; identical matrix for all training seeds'}


def prepare() -> None:
 import numpy as np
 import pandas as pd
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'inputs').mkdir(exist_ok=True)
 profiles={}
 for dataset in DATASETS:
  profile=input_profile(dataset)
  meta=pd.read_csv(ROOT/profile['source_metadata'],dtype={'spot':str})
  pca=pd.read_csv(ROOT/profile['source_pca']).to_numpy(dtype=np.float32)
  assert len(meta)==len(pca) and len(meta.spot.unique())==len(meta)
  assert int(meta.target_k.iloc[0])==profile['target_k']
  spatial=meta[['pxl_x','pxl_y']].to_numpy(dtype=np.float32)
  frozen=OUT/'inputs'/f'{dataset}.npz'
  if not frozen.exists():
   np.savez_compressed(frozen,pca=pca,spatial=spatial,truth=meta.ground.to_numpy(int),
                       obs_names=meta.spot.to_numpy(str))
  saved=np.load(frozen)
  assert np.array_equal(saved['pca'],pca) and np.array_equal(saved['spatial'],spatial)
  profile.update({'input_npz':rel(frozen),'pca_shape':list(pca.shape),
                  'pca_float32_sha256':array_sha(pca),'spatial_float32_sha256':array_sha(spatial),
                  'source_sha256':{key:sha(ROOT/profile[key]) for key in ['source_pca','source_metadata']},
                  'input_npz_sha256':sha(frozen)})
  profiles[dataset]=profile
 json_write(OUT/'frozen_inputs.json',profiles)
 sparse=ROOT/'benchmarks/external_official_20260811/bounded_spagcn_graphst.py'
 official=ROOT/'benchmarks/external_official_20260811/run_python_methods.py'
 protocol={
  'seeds':list(range(10)),'n_expected_runs':120,'methods':METHODS,'datasets':DATASETS,
  'fixed_inputs':'archived shared PCA50 per dataset; immutable across training seeds',
  'seed0_reused':False,'uncertainty':'full model-training and clustering initialization, conditional on fixed shared preprocessing; not biological replicates',
  'statistical_summary':'arithmetic mean and sample standard deviation ddof=1 per method/dataset',
  'SpaGCN':{'backend':'existing compute-bounded sparse GCN+DEC','device':'cpu','epochs_cap':80,'learning_rate':.05,'alpha':.2,'target_update_interval':3,'label_change_tolerance':.005,'gaussian_kernel_neighbors':15,'p':.5,'init':'known-K KMeans n_init20','collapse_recovery':'known-K KMeans n_init20 on learned embedding','visium_refinement':'original 6NN hexagon rule; skip only if target K lost'},
  'GraphST':{'backend':'existing compute-bounded sparse encoder','device':'cpu','graph_neighbors':3,'hidden_dimensions':64,'output_embedding':'reconstructed PCA50 features','learning_rate':.001,'reconstruction_weight':10.,'contrastive_weight':1.,'epochs_rule':'N<=1500:240; N<=3000:180; N<=4500:150; otherwise:120','decoder':'PCA20 then GaussianMixture tied covariance n_init10 max_iter500 reg_covar1e-6','refinement':'original 50NN majority; skip only if target K lost'},
  'STAGATE':{'backend':'official STAGATE_pyG full training then native R mclust EEE','device':'cuda:0','hidden_dimensions':[512,30],'epochs':1000,'learning_rate':.001,'weight_decay':.0001,'gradient_clip':5.,'radius':'exact original runner computation, 1.5*median(NearestNeighbors(n_neighbors=2).kneighbors()[0][:,1])','decoder':'native R mclust EEE; seed matches training seed','recording_only_changes':'loss snapshots plus initialization/final checkpoints; no optimizer/model changes'},
  'source_code_sha256':{rel(sparse):sha(sparse),rel(official):sha(official)},
  'input_profiles':profiles,
 }
 protocol['STAGATE']['decoder_failure_policy']=DECODER_POLICY
 json_write(OUT/'protocol.json',protocol)
 stagate_jobs=[{'method':'STAGATE','dataset':d,'seed':s,'target_k':SOURCE[d][3]}
               for s in range(10) for d in DATASETS]
 for part in range(2):
  pd.DataFrame(stagate_jobs[part::2]).to_csv(OUT/f'decoder_jobs_{part}.csv',index=False)
 for method in METHODS:
  for dataset in DATASETS:
   for seed in range(10):run_dir(method,dataset,seed).mkdir(parents=True,exist_ok=True)
 print('Prepared frozen inputs and 120 fixed-profile jobs',flush=True)


def load_data(dataset: str):
 import numpy as np
 profile=json.loads((OUT/'frozen_inputs.json').read_text(encoding='utf-8'))[dataset]
 z=np.load(ROOT/profile['input_npz'])
 return SimpleNamespace(slice_id=dataset,pca=z['pca'],spatial=z['spatial'],truth=z['truth'],
                        obs_names=z['obs_names'],n_clusters=profile['target_k'],platform=profile['platform'],
                        graphst_datatype=profile['graphst_datatype']),profile


def run_dir(method: str,dataset: str,seed: int) -> Path:
 return OUT/method/dataset/f'seed_{seed}'


def old_source(method: str,dataset: str) -> Path:
 if method=='STAGATE':
  return ROOT/SOURCE[dataset][0]/'native_mclust_results/predictions/STAGATE'/f'{dataset}.csv'
 folder='external_spagcn_graphst_mouse_brain_k52_20260812' if dataset=='Mouse_Brain_Anterior' else 'external_spagcn_graphst_sparse_20260812'
 return ROOT/'results'/folder/'predictions'/method/f'{dataset}.csv'


def finish(method: str,dataset: str,seed: int,labels,metadata: dict,seconds: float) -> None:
 import numpy as np
 import pandas as pd
 from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
 data,profile=load_data(dataset)
 labels=np.asarray(labels).reshape(-1)
 assert len(labels)==len(data.truth) and np.isfinite(labels.astype(float)).all()
 folder=run_dir(method,dataset,seed)
 predictions=pd.DataFrame({'spot':data.obs_names,'ground':data.truth,'prediction':labels})
 predictions.to_csv(folder/'predictions.csv',index=False)
 row={'method':method,'dataset':dataset,'seed':int(seed),'status':'completed',
      'n_spots':len(labels),'target_k':int(data.n_clusters),'predicted_k':int(np.unique(labels).size),
      'ARI':float(adjusted_rand_score(data.truth,labels)),
      'NMI':float(normalized_mutual_info_score(data.truth,labels,average_method='arithmetic')),
      'runtime_seconds':float(seconds),'full_model_training_repeated':True,
      'frozen_input':profile['input_npz'],'input_npz_sha256':profile['input_npz_sha256'],
      'prediction_file':rel(folder/'predictions.csv'),'prediction_sha256':sha(folder/'predictions.csv'),
      'backend_metadata':metadata}
 if seed==0:
  source=old_source(method,dataset)
  old=pd.read_csv(source,dtype={'spot':str}).set_index('spot').reindex(data.obs_names)
  old_labels=old.prediction.to_numpy()
  row['historical_seed0_comparison']={'source':rel(source),'source_sha256':sha(source),
       'partition_ARI':float(adjusted_rand_score(old_labels,labels)),
       'same_partition':bool(adjusted_rand_score(old_labels,labels)>1-1e-12),
       'historical_ARI':float(adjusted_rand_score(data.truth,old_labels)),
       'historical_NMI':float(normalized_mutual_info_score(data.truth,old_labels))}
 json_write(folder/'metrics.json',row)
 print(f'COMPLETE {method} {dataset} seed={seed} ARI={row["ARI"]:.6f} NMI={row["NMI"]:.6f} seconds={seconds:.1f}',flush=True)


def train_stagate(data,seed: int,artifact: Path):
 import numpy as np
 import torch
 from benchmarks.external_official_20260811.run_python_methods import run_stagate
 module=importlib.import_module('STAGATE_pyG.Train_STAGATE')
 original_class=module.STAGATE
 original_loss=module.F.mse_loss
 models=[];losses=[]
 def recorded_constructor(*args,**kwargs):
  model=original_class(*args,**kwargs)
  torch.save(model.state_dict(),artifact/'initialization.pt')
  models.append(model)
  return model
 def recorded_loss(*args,**kwargs):
  loss=original_loss(*args,**kwargs)
  losses.append(float(loss.detach().cpu()))
  return loss
 module.STAGATE=recorded_constructor
 module.F.mse_loss=recorded_loss
 try:
  labels,metadata=run_stagate(data,seed,artifact)
 finally:
  module.STAGATE=original_class
  module.F.mse_loss=original_loss
 assert len(models)==1 and len(losses)==1000
 torch.save(models[0].state_dict(),artifact/'model_state.pt')
 json_write(artifact/'training_curve.json',{'mse_loss':losses})
 embedding=np.load(artifact/'embedding.npy')
 import pandas as pd
 pd.DataFrame(embedding).to_csv(artifact/'embedding.csv.gz',index=False,header=False,compression='gzip')
 metadata['full_training_epochs']=len(losses)
 metadata['provisional_kmeans_not_reported']=True
 return metadata


def worker(kind: str,part: int=0) -> None:
 import numpy as np
 import torch
 from threadpoolctl import threadpool_limits
 threads=4 if kind=='cpu' else 1
 torch.set_num_threads(threads)
 threadpool_limits(threads)
 if kind=='gpu':
  assert torch.cuda.is_available()
  jobs=[(d,'STAGATE',s) for s in range(10) for d in DATASETS][part::2]
 else:
  jobs=[(d,m,s) for s in range(10) for d in DATASETS for m in ['SpaGCN','GraphST']]
 from benchmarks.external_official_20260811.bounded_spagcn_graphst import run_spagcn_bounded,run_graphst_bounded
 for dataset,method,seed in jobs:
  folder=run_dir(method,dataset,seed)
  if (folder/'metrics.json').exists() or (kind=='gpu' and (folder/'training_done.json').exists()):continue
  artifact=folder/'artifacts';artifact.mkdir(parents=True,exist_ok=True)
  data,profile=load_data(dataset)
  protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
  config={'method':method,'dataset':dataset,'training_seed':seed,'decoder_seed':seed,
          'fixed_profile':protocol[method],'input_profile':profile,'cpu_threads':threads,
          'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
          'device':torch.cuda.get_device_name(0) if kind=='gpu' else 'cpu'}
  json_write(folder/'config.json',config)
  log=(folder/'training.log').open('w',encoding='utf-8')
  started=time.monotonic()
  print(f'START {method} {dataset} seed={seed}',flush=True)
  try:
   with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
    if method=='STAGATE':
     metadata=train_stagate(data,seed,artifact)
     elapsed=time.monotonic()-started
     json_write(folder/'training_done.json',{'runtime_seconds':elapsed,'metadata':metadata})
    else:
     function=run_spagcn_bounded if method=='SpaGCN' else run_graphst_bounded
     labels,metadata=function(data,seed,artifact)
     elapsed=time.monotonic()-started
     finish(method,dataset,seed,labels,metadata,elapsed)
   print(f'TRAINED {method} {dataset} seed={seed} seconds={elapsed:.1f}',flush=True)
  except Exception as error:
   traceback.print_exc(file=log)
   json_write(folder/'failed.json',{'method':method,'dataset':dataset,'seed':seed,'error':str(error),'traceback':traceback.format_exc()})
   print(f'FAILED {method} {dataset} seed={seed}: {error}',flush=True)
  finally:
   log.close()
   if torch.cuda.is_available():torch.cuda.empty_cache()


def finalize_decoders() -> None:
 import pandas as pd
 for dataset in DATASETS:
  for seed in range(10):
   folder=run_dir('STAGATE',dataset,seed)
   if (folder/'metrics.json').exists() or not (folder/'decoder_result.csv').exists():continue
   training=json.loads((folder/'training_done.json').read_text(encoding='utf-8'))
   result=pd.read_csv(folder/'decoder_result.csv')
   metadata=training['metadata']
   metadata.update({'cluster_backend':'native R mclust EEE','mclust_version':str(result.mclust_version.iloc[0]),
                    'mclust_runtime_seconds':float(result.runtime_seconds.iloc[0]),'mclust_bic':float(result.bic.iloc[0])})
   initialization=str(result.initialization.iloc[0]) if 'initialization' in result else 'native_default'
   metadata.update({'decoder_failure_policy':DECODER_POLICY,'decoder_initialization':initialization,
                    'decoder_fallback_used':initialization!='native_default'})
   finish('STAGATE',dataset,seed,result.prediction.to_numpy(),metadata,
          training['runtime_seconds']+float(result.runtime_seconds.iloc[0]))


def summary() -> dict:
 import pandas as pd
 rows=[json.loads(path.read_text(encoding='utf-8')) for path in OUT.glob('*/*/seed_*/metrics.json')]
 failed=[rel(path) for path in OUT.glob('*/*/seed_*/failed.json')]
 decoder_failed=[rel(path) for path in OUT.glob('*/*/seed_*/decoder_failed.txt')]
 if rows:
  table=pd.DataFrame([{k:v for k,v in row.items() if k not in ['backend_metadata','historical_seed0_comparison']} for row in rows])
  table['dataset']=table['dataset'].replace({'Mouse_Brain_Anterior':'Mouse_Brain_Anterior_K52'})
  table['prediction_path']=table['prediction_file']
  table['config_path']=[rel(Path(ROOT/path).parent/'config.json') for path in table['prediction_file']]
  table['seed0_reused']=False
  table=table.sort_values(['method','dataset','seed'])
  table.to_csv(OUT/'per_run.csv',index=False)
  for filename in ['runs.csv']:
   temporary=OUT/(filename+'.tmp')
   table.to_csv(temporary,index=False)
   temporary.replace(OUT/filename)
  grouped=table.groupby(['method','dataset']).agg(n_seeds=('seed','nunique'),ARI_mean=('ARI','mean'),ARI_std=('ARI','std'),NMI_mean=('NMI','mean'),NMI_std=('NMI','std'),runtime_mean=('runtime_seconds','mean')).reset_index()
  temporary=OUT/'summary.csv.tmp'
  grouped.to_csv(temporary,index=False)
  temporary.replace(OUT/'summary.csv')
 comparisons=[{'method':row['method'],'dataset':row['dataset'],**row['historical_seed0_comparison']} for row in rows if 'historical_seed0_comparison' in row]
 if comparisons:pd.DataFrame(comparisons).to_csv(OUT/'historical_seed0_comparison.csv',index=False)
 if rows:
  seed0=[]
  for row in rows:
   if row['seed']!=0:continue
   item={k:v for k,v in row.items() if k!='backend_metadata'}
   item['dataset']='Mouse_Brain_Anterior_K52' if item['dataset']=='Mouse_Brain_Anterior' else item['dataset']
   item['prediction_path']=item['prediction_file']
   item['config_path']=rel((ROOT/item['prediction_file']).parent/'config.json')
   seed0.append(item)
  json_write(OUT/'seed0_manifest.json',{'runs':seed0,'seed0_reused':False,'full_training_repeated':True})
 result={'completed_runs':len(rows),'expected_runs':120,'training_failures':failed,'decoder_failures':decoder_failed,
         'complete':len(rows)==120 and not failed and not decoder_failed,
         'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 json_write(OUT/'status.json',result)
 return result


def r_environment() -> dict:
 env=os.environ.copy()
 p=str(R_PREFIX)
 env['R_HOME']=(R_PREFIX/'lib/R').as_posix()
 env['R_LIBS']=(R_PREFIX/'lib/R/library').as_posix()
 env['PATH']=';'.join([p+'\\Library\\bin',p+'\\Library\\mingw-w64\\bin',p+'\\lib\\R\\bin\\x64',p+'\\Scripts',p,env['PATH']])
 for name in ['LANG','LC_ALL','LC_CTYPE']:env[name]='English_United States.utf8'
 env['R_ENABLE_JIT']='0';env['R_DEFAULT_PACKAGES']='NULL'
 for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:env[name]='1'
 return env


def launch() -> None:
 prepare()
 logs=OUT/'worker_logs';logs.mkdir(exist_ok=True)
 processes=[];handles=[]
 for kind,part in [('cpu',0),('gpu',0),('gpu',1)]:
  env=os.environ.copy()
  threads='4' if kind=='cpu' else '1'
  for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[name]=threads
  env['PYTHONUNBUFFERED']='1';env['PYTHONIOENCODING']='utf-8'
  log=(logs/f'{kind}_{part}.log').open('w',encoding='utf-8');handles.append(log)
  command=[str(PYTHON),str(Path(__file__)), '--worker',kind,'--part',str(part)]
  p=subprocess.Popen(command,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  processes.append((f'{kind}_{part}',p))
 for part in range(2):
  log=(logs/f'R_decoder_{part}.log').open('w',encoding='utf-8');handles.append(log)
  command=[str(R_PREFIX/'Scripts/Rscript.exe'),'--vanilla',str(CODE/'neural_mclust_policy.R'),
           str(OUT/f'decoder_jobs_{part}.csv'),str(OUT)]
  p=subprocess.Popen(command,cwd=str(ROOT),env=r_environment(),stdout=log,stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  processes.append((f'R_decoder_{part}',p))
 json_write(OUT/'processes.json',{'processes':[{'worker':name,'pid':p.pid} for name,p in processes]})
 last=-1
 while True:
  finalize_decoders()
  status=summary()
  if status['completed_runs']!=last:
   print(json.dumps(status),flush=True);last=status['completed_runs']
  if all(p.poll() is not None for _,p in processes):break
  if any(p.poll() not in [None,0] for _,p in processes):
   print('Worker non-zero exits:',[(name,p.poll()) for name,p in processes if p.poll() not in [None,0]],flush=True)
  time.sleep(5)
 finalize_decoders();status=summary()
 for h in handles:h.close()
 json_write(OUT/'worker_exit_codes.json',{name:p.returncode for name,p in processes})
 # Source inputs and source algorithms remain unchanged after the full run.
 protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
 for source,digest in protocol['source_code_sha256'].items():assert sha(ROOT/source)==digest
 for profile in protocol['input_profiles'].values():
  for source,digest in profile['source_sha256'].items():assert sha(ROOT/profile[source])==digest
 print('FINAL',json.dumps(status),flush=True)
 if not status['complete']:raise SystemExit(1)


if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--worker',choices=['cpu','gpu'])
 parser.add_argument('--part',type=int,default=0)
 parser.add_argument('--prepare',action='store_true')
 parser.add_argument('--summary',action='store_true')
 args=parser.parse_args()
 if args.worker:worker(args.worker,args.part)
 elif args.prepare:prepare()
 elif args.summary:finalize_decoders();print(json.dumps(summary(),indent=2))
 else:launch()
