import pandas as pd
from emissionguard.train import run_split

def test_run_splits_are_disjoint():
    rows=[]
    for scenario in ["normal","dpf_restriction","scr_degradation"]:
        for i in range(20): rows.append({"run_id":f"{scenario}_{i}","scenario":scenario})
    mapping=run_split(pd.DataFrame(rows),seed=4)
    groups={name:{rid for rid,split in mapping.items() if split==name} for name in ["train","validation","test"]}
    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]
    assert len(mapping)==60
