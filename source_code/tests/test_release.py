"""Check that reference annotations are not used by fixed-K inference."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import yaml
from HGB_ST.train import make_synthetic_data, run_pipeline

class ReleaseTests(unittest.TestCase):
    def test_fixed_k_inference_without_reference_labels(self):
        root=Path(__file__).resolve().parents[1]
        cfg=yaml.safe_load((root/"configs/synthetic.yaml").read_text())
        cfg["hierarchy"]["target_counts"]=[30,15,8]
        cfg["preprocessing"]["n_components"]=10
        cfg["visualization"]["enabled"]=False
        data=make_synthetic_data(seed=42,n_spots=180,n_genes=36)
        without_labels=copy.deepcopy(data)
        without_labels.labels=None
        with TemporaryDirectory() as temp, threadpool_limits(limits=1):
            cfg["output_dir"]=str(Path(temp)/"annotated")
            run_pipeline(cfg,data_override=data)
            cfg["output_dir"]=str(Path(temp)/"unannotated")
            run_pipeline(cfg,data_override=without_labels)
            a=np.load(Path(temp)/"annotated/spot_probabilities.npy")
            b=np.load(Path(temp)/"unannotated/spot_probabilities.npy")
            np.testing.assert_array_equal(a,b)

if __name__=="__main__": unittest.main()
