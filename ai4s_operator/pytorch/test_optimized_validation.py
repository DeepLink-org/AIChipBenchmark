"""The final paired report must not classify missing or changed configurations as unstable."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import run_stability_experiment as shared
import run_optimized_validation as validation


class OptimizedReportTests(unittest.TestCase):
    def test_cv_only_and_failed_changed_or_uncached_runs_are_excluded(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            ops=[{"operator":f"Op{i:03d}","case_id":f"case{i}",
                  "test_group":"previously_variable" if i<5 else "stable_control"} for i in range(100)]
            shared.save(root/'stability_100_selection.json',{'operators':ops})
            shared.save(root/'preflight_manifest.json',{o['operator']:{'graph_repeats':2,'status':'success'} for o in ops})
            for label in ['baseline','auto']:
                for op in ops:
                    for rnd,value in enumerate([100,100,100,100,106] if label=='baseline' else [100]*5,1):
                        d={'status':'success','case_id':op['case_id'],'dtype':'float32','with_backward':True,
                           'graph_repeats':1 if label=='baseline' else 2,'warmup':20,'warmup_seconds':0.0,
                           'iterations':100,'execution_mode':'cuda_graph','timing_method':'cuda_event',
                           'timing_scope':label,'seed':42,'torch_version':'test','cuda_version':'test',
                           'sample_unit':label,'graph_buffer_layout':label,
                           'graph_calibration':{'plan_reused':True},
                           'samples':{'device_elapsed_us':[value]*100},
                           'metrics':{'mean_time_us':value,'peak_memory_mib':1}}
                        if label=='auto' and rnd==5:
                            if op['operator']=='Op000':d={'status':'unsupported_cuda_graph','error':'fixture'}
                            if op['operator']=='Op001':d['graph_repeats']=4
                            if op['operator']=='Op002':d['graph_calibration']['plan_reused']=False
                        shared.save(root/'validation'/f'round_{rnd:02d}'/label/op['operator']/'result.json',d)
            r=validation.analyze(root)
            self.assertEqual(r['configurations']['baseline']['all'],{'stable':100})
            self.assertEqual(r['configurations']['auto']['all'],{'failed_or_incomparable':3,'stable':97})
            self.assertEqual(r['regressed_past_3pct_count'],0)


if __name__=='__main__':unittest.main()
