"""Attach the common mclust policy and validate all already-successful fits.

This is metadata finalization only. It never recomputes or changes predictions.
All forty default fits must be valid, so the fallback is not invoked here.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from benchmarks.baseline_10seed_unified_20261208 import shared_runner as runner
from benchmarks.baseline_10seed_unified_20261208.shared_mclust_policy import POLICY

def main():
    out=runner.OUT
    assert (out/'completion.json').exists()
    rows=pd.read_csv(out/'runs.csv');assert len(rows)==160
    audits=[]
    for dataset in runner.DATASETS:
        profile_path=out/'profiles'/f'BANKSY__{dataset}.json'
        profile=json.loads(profile_path.read_text(encoding='utf-8'))
        profile['numerical_failure_policy']=POLICY
        runner.write_json(profile_path,profile)
        for seed in runner.SEEDS:
            path=out/'runs/BANKSY'/dataset/f'seed_{seed}'
            native=pd.read_csv(path/'native_mclust.csv')
            assert len(native)>0 and np.isfinite(native.prediction.to_numpy()).all()
            assert native.bic.nunique()==1 and np.isfinite(native.bic.to_numpy()).all()
            pred=pd.read_csv(path/'predictions.csv')
            assert len(native)==len(pred) and np.array_equal(native.prediction,pred.prediction)
            cfg=json.loads((path/'config.json').read_text(encoding='utf-8'))
            cfg['profile']=profile;runner.write_json(path/'config.json',cfg)
            row=json.loads((path/'metrics.json').read_text(encoding='utf-8'))
            assert runner.sha(path/'predictions.csv')==row['prediction_sha256']
            row['configuration_sha256']=runner.sha(path/'config.json')
            row['numerical_failure_policy']=POLICY
            row['mclust_initialization_used']='valid default initialization'
            row['mclust_fallback_used']=False
            row['selected_BIC']=float(native.bic.iloc[0])
            runner.write_json(path/'metrics.json',row)
            audits.append({'dataset':runner.canonical(dataset),'method':'BANKSY','seed':seed,
              'default_fit_valid':True,'fallback_used':False,'selected_BIC':row['selected_BIC'],
              'configured_G':row['target_k'],'occupied_clusters':row['predicted_k'],
              'prediction_sha256_unchanged':row['prediction_sha256']})
    runner.summarize()
    runner.write_json(out/'mclust_policy_audit.json',{'policy':POLICY,'n_default_fits':40,
      'n_fallback_fits':0,'annotation_free_validity_check':True,'prediction_files_unchanged':True,
      'execution_note':'The original batch returned valid default fits for all 40 runs. The common fallback policy was documented after execution; no fallback or numerical modification was necessary.',
      'runs':audits})
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    protocol['numerical_failure_policy']=POLICY
    protocol['metadata_finalizer_source_sha256']=runner.sha(Path(__file__))
    protocol['all_40_default_fits_pass_finite_classification_and_BIC']=True
    runner.write_json(out/'protocol.json',protocol)
    print('PASS: 40 valid default mclust fits; common fallback documented, zero predictions changed.')

if __name__=='__main__':main()
