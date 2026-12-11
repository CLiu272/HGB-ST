from pathlib import Path
import json
import h5py
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/simple_hierarchical_fusion_full_benchmark_20260822/seed0'


def specs():
    out=[]
    for family in ['MBA','MOSTA','mPFC','HPR','HBC','STARmap']:
        for p in sorted((BASE/family).glob('*/run_config.yaml')):
            cfg=yaml.safe_load(p.read_text(encoding='utf-8'))
            out.append((family,p.parent.name,p,cfg))
    for p in sorted((ROOT/'results/dlpfc_shared_parameter_tuning_20260823/final_shared_config').glob('*/run_config.yaml')):
        out.append(('DLPFC',p.parent.name,p,yaml.safe_load(p.read_text(encoding='utf-8'))))
    return out


def main():
    for family,name,p,cfg in specs():
        path=Path(cfg['data']['path'])
        file=next(path.glob('filtered_feature_bc_matrix*.h5')) if path.is_dir() else path
        with h5py.File(file,'r') as h:
            if path.is_dir():
                data=h['matrix/data'][:]
                print(family,name,'Visium counts',h['matrix/shape'][:].tolist(),data.max())
            else:
                node=h['X']
                a=node['data'][:100000] if isinstance(node,h5py.Group) else node[:100]
                nz=a[a!=0]
                print(family,name,'X',dict(node.attrs),'max',float(a.max()),'negative',bool((a<0).any()),'integer_frac',float(np.isclose(nz,np.round(nz),atol=1e-5).mean()),'raw',list(h.get('raw',{})),'layers',list(h.get('layers',{})))
                var=h['var']; key=var.attrs.get('_index','_index')
                print(' genes',var[key][:8], 'uns',list(h.get('uns',{})))
        assert (p.parent/'spot_clusters.csv').exists()


if __name__=='__main__': main()
