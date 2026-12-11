"""Disclosed DR-SC numerical-bracket recovery plus40graph/RNG equivalence checks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import r_dispatch as core
from r_verify import fingerprint
OUT=core.OUT/'recovery'
DATASET='STARmap_visual_cortex'


def graph_check(dataset,seed):
    source=core.OUT/dataset/'DR-SC'/f'seed{seed}/config.json'
    dest=OUT/'graph_checks'/dataset/f'seed{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'run.log').open('w',encoding='utf-8') as log:
        p=subprocess.run([str(core.R_SCRIPT),'--vanilla',core.relative(HERE/'r_drsc_graph_check.R'),
                          core.relative(source),core.relative(dest)],cwd=core.ROOT,env=core.r_env(),
                          stdout=log,stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
    if p.returncode:raise RuntimeError('DRSC graph check failed: '+core.relative(dest/'run.log'))
    result=core.read_json(dest/'result.json')
    result['input_config_sha256']=core.sha(source)
    result['graph_proof_files']={name:{'path':core.relative(dest/name),'sha256':core.sha(dest/name)}
                               for name in ['native_graph.rds','guarded_graph.rds','native_post_graph_rng.rds','guarded_post_graph_rng.rds']}
    core.write_json(dest/'result.json',result)
    print('GRAPH EQUIVALENCE',dataset,seed,'nativevalid',result['native_graph_valid'],flush=True)
    return result


def recover(job):
    folder=core.ROOT/job['output_dir']
    if (folder/'metrics.json').exists():
        row=core.read_json(folder/'metrics.json')
        assert row['config_sha256']==core.sha(folder/'config.json')
        assert row['predictions_sha256']==core.sha(folder/'predictions.csv')
        print('VERIFIED EXISTING DRSC RECOVERY; sampler not repeated',flush=True)
        return row
    with (folder/'run.log').open('w',encoding='utf-8') as log:
        p=subprocess.run([str(core.R_SCRIPT),'--vanilla',core.relative(HERE/'r_drsc_recover.R'),
                          core.relative(folder/'config.json')],cwd=core.ROOT,env=core.r_env(),
                          stdout=log,stderr=subprocess.STDOUT,
                          creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
    result=core.read_json(folder/'run_result.json');result['exit_code']=p.returncode
    if p.returncode or result['status']!='success':
        result['status']='failed';core.write_json(folder/'run_result.json',result)
        raise RuntimeError('DRSC7recovery failed; raw failure retained')
    core.write_json(folder/'run_result.json',result)
    row=core.evaluate(job,result)
    row['recovery_of']=job['recovery_of'];row['numerical_validity_policy']=core.relative(OUT/'drsc_uniform_policy.json')
    core.write_json(folder/'metrics.json',row)
    import pandas as pd
    pd.DataFrame([row]).to_csv(OUT/'drsc_runs.csv',index=False)
    print('DRSC RECOVERY SUCCESS',row,flush=True)
    return row


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    failed=core.OUT/DATASET/'DR-SC/seed7'
    assert core.read_json(failed/'run_result.json')['status']=='failed'
    original=core.read_json(failed/'config.json')
    policy={'scope':{'method':'DR-SC','datasets':core.DATASETS,'seeds':list(range(10)),
                      'Visium':'native getAdj_reg unchanged; bracket rule applies only to getAdj_auto'},
            'amendment':'failure-triggered geometry-only upper-bracket robustness amendment; not exact executable equivalence on invalid branch',
            'valid_paths':'attempt native function first; identical returned graph and post-call RNG',
            'failure_trigger':'exact native sampled-radius.upper full-data median-degree<4 error before bisection/model',
            'recovery':'replay same sampled100indices; double finite positive upper until bracket valid; restore RNG then original getAdj_auto with that upper',
            'unchanged':'target median degree4--6; native30iteration bisection; knownK;500variancegenes;q15;approxPCA;coreNum1;allnative model parameters',
            'randomness':'post-graph RNG must equal original failed call; no retrydifferentseed',
            'reference_use':'none for bracket/graph; scores only after model output',
            'failure_retention':{'directory':core.relative(failed),'log_sha256':core.sha(failed/'run.log'),
                                 'run_result_sha256':core.sha(failed/'run_result.json')},
            'native_source_Dll_and_frozen_runner_modified':False,
            'guard_source':{'path':core.relative(HERE/'r_drsc_guard.R'),'sha256':core.sha(HERE/'r_drsc_guard.R')}}
    core.write_json(OUT/'drsc_uniform_policy.json',policy)
    folder=OUT/DATASET/'DR-SC/seed7';folder.mkdir(parents=True,exist_ok=True)
    job=dict(original);job['output_dir']=core.relative(folder);job['recovery_of']=core.relative(failed)
    job['recovery_policy']={'path':core.relative(OUT/'drsc_uniform_policy.json'),'sha256':core.sha(OUT/'drsc_uniform_policy.json')}
    job['recovery_runner']={'path':core.relative(HERE/'r_drsc_recover.R'),'sha256':core.sha(HERE/'r_drsc_recover.R')}
    core.write_json(folder/'config.json',job)
    results=[]
    with ThreadPoolExecutor(max_workers=9) as pool:
        futures={pool.submit(recover,job):'sampler'}
        for dataset in core.DATASETS:
            for seed in range(10):futures[pool.submit(graph_check,dataset,seed)]=(dataset,seed)
        for f in as_completed(futures):
            value=f.result()
            if futures[f]!='sampler':results.append(value)
    assert len(results)==40
    invalid=[x for x in results if not x['native_graph_valid']]
    assert len(invalid)==1 and invalid[0]['dataset']==DATASET and invalid[0]['seed']==7
    assert all(x['valid_graph_and_RNG_exactly_identical'] for x in results if x['native_graph_valid'])
    assert all(x['native_post_call_RNG_preserved'] for x in results)
    assert fingerprint()==core.read_json(core.OUT/'library_fingerprint_checkpoint.json')['files']
    core.write_json(OUT/'drsc_audit.json',{'n_graph_equivalence_checks':40,'all39accepted_graphs_and_RNG_exactly_identical':True,
                    'STARmap7_invalid_native_bracket_reproduced':True,'same_post_graph_RNG_as_failed_native_call':True,
                    'target_degree4to6_and_native_model_preserved':True,'native_sources_libraries_frozen_runner_unchanged':True,
                    'failed_original_attempt_preserved':True,'successful_recovery_rows':1,
                    'checks':sorted(results,key=lambda x:(x['dataset'],x['seed']))})
    # Both controllers have separate per-job metrics, so aggregation is safe
    # even if the BASS recovery writer finished at an earlier time.
    import pandas as pd
    rows=[core.read_json(p) for p in OUT.glob('*/*/seed*/metrics.json')]
    assert len(rows)==2
    pd.DataFrame(rows).sort_values(['dataset','method','seed']).to_csv(OUT/'runs.csv',index=False)
    print('DRSC GRAPH AUDIT PASS:40checks; both successful recovery rows merged.',flush=True)


if __name__=='__main__':main()
