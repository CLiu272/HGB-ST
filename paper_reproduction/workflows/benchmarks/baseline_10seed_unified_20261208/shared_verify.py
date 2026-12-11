"""Independent file-level verification of the 160 shared-baseline evaluations."""
from __future__ import annotations

import hashlib
import json
import os
import statistics
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/baseline_10seed_unified_20261208/shared'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    rows=pd.read_csv(OUT/'runs.csv')
    assert len(rows)==160 and not rows.duplicated(['dataset','method','seed']).any()
    summary=pd.read_csv(OUT/'summary.csv').set_index(['dataset','method'])
    input_checks={}
    profiles={}
    cache={}
    for path in sorted((OUT/'profiles').glob('*.json')):
        p=json.loads(path.read_text(encoding='utf-8'));key=(p['dataset'],p['method']);profiles[key]=p
        for field,hashed in [('original_parameter_record','original_parameter_record_sha256'),
                             ('original_seed0_prediction','original_seed0_prediction_sha256'),
                             ('input_cache','input_cache_sha256')]:
            assert sha(ROOT/p[field])==p[hashed]
        old=json.loads((ROOT/p['original_parameter_record']).read_text(encoding='utf-8'))
        if p['method'] in ['Leiden','UTAG']:
            assert p['parameters']['resolution']==float(old['resolution'])
        if p['method']=='MENDER':
            assert p['parameters']['cell_state_resolution']==float(old['cell_state_resolution'])
            assert p['parameters']['final_resolution']==float(old['final_resolution'])
        if p['dataset'] not in cache:
            x=np.load(ROOT/p['input_cache'],allow_pickle=False)
            cache[p['dataset']]={k:x[k] for k in x.files}
    for path in sorted((OUT/'inputs').glob('*/provenance.json')):
        p=json.loads(path.read_text(encoding='utf-8'))
        assert sha(ROOT/p['pca_source'])==p['pca_source_sha256']
        assert sha(ROOT/p['metadata_source'])==p['metadata_source_sha256']
        assert p['preprocessing_seed']==0
        expected=pd.read_csv(ROOT/p['pca_source']).to_numpy(dtype=np.float32)
        assert np.array_equal(expected,cache[p['dataset']]['pca'])
        input_checks[p['dataset']]={'exact_saved_PCA_float32':True,'source_files_unchanged':True}
    checks=[]
    for (dataset,method),group in rows.groupby(['dataset','method']):
        assert set(group.seed.astype(int))==set(range(10)) and len(group)==10
        profile=profiles[dataset,method];data=cache[dataset]
        ari_values=[];nmi_values=[];pred_hashes=[]
        for _,r in group.iterrows():
            assert r.status=='completed'
            cfg=json.loads((ROOT/r.config_path).read_text(encoding='utf-8'))
            assert cfg['profile']==profile and cfg['algorithm_seed']==int(r.seed)
            assert sha(ROOT/r.prediction_path)==r.prediction_sha256
            pred=pd.read_csv(ROOT/r.prediction_path,dtype={'spot':str})
            assert pred.spot.is_unique and set(pred.spot)==set(data['spots'])
            pred=pred.set_index('spot').loc[data['spots']]
            assert np.array_equal(pred.ground.to_numpy(),data['truth'])
            labels=pred.prediction.to_numpy(int)
            ari=float(adjusted_rand_score(data['truth'],labels))
            nmi=float(normalized_mutual_info_score(data['truth'],labels,average_method='arithmetic'))
            assert abs(ari-r.ARI)<1e-12 and abs(nmi-r.NMI)<1e-12
            ari_values.append(ari);nmi_values.append(nmi);pred_hashes.append(r.prediction_sha256)
        s=summary.loc[dataset,method]
        assert int(s.n_seeds)==10
        for metric,values in [('ARI',ari_values),('NMI',nmi_values)]:
            assert abs(float(s[metric+'_mean'])-statistics.mean(values))<1e-12
            assert abs(float(s[metric+'_std'])-statistics.stdev(values))<1e-12
        checks.append({'dataset':dataset,'method':method,'n_completed':10,
                       'mean_and_sample_std_independently_verified':True,
                       'only_algorithm_seed_differs_in_run_configuration':True,
                       'unique_prediction_file_hashes':len(set(pred_hashes))})
    report={'completed_runs':160,'method_dataset_groups':16,'all_groups_n10':True,
            'all_scores_rescored_from_predictions':True,'sample_std_ddof':1,
            'frozen_resolutions_verified':True,'inputs':input_checks,'groups':checks}
    temp=OUT/'independent_verification.json.tmp'
    temp.write_text(json.dumps(report,indent=2),encoding='utf-8')
    os.replace(temp,OUT/'independent_verification.json')
    print('PASS independent audit: 160 predictions, fixed profiles/resolutions, exact frozen inputs, and 16 sample mean/SD summaries.')


if __name__=='__main__':main()
