import numpy as np
import pandas as pd
from emissionguard.features import apparent_efficiency, trailing_features
from emissionguard.benchmark import rolling_naive, rolling_prefix, rolling_streaming
from emissionguard.simulate import generate
from emissionguard.ingest import validate_frame

def test_efficiency_and_invalid_zero():
    eta,mask=apparent_efficiency([500,0,100],[100,0,120])
    assert eta[0]==80 and np.isnan(eta[1]) and eta[2]<0
    assert mask.tolist()==[True,False,True]

def test_seeded_simulator_reproducible_and_truth_separate():
    cfg={"seed":1,"runs":6,"duration_s":20}
    a,t=generate(cfg); b,u=generate(cfg)
    pd.testing.assert_frame_equal(a,b); pd.testing.assert_frame_equal(t,u)
    assert "scenario" not in a.columns and "scenario" in t.columns

def test_run_boundary_features_reset():
    d=pd.DataFrame({"run_id":["a","a","b","b"],"timestamp_s":[0,1,0,1],"nox_in_ppm":[100]*4,"nox_out_ppm":[50]*4,"dpf_dp_kpa":[1,2,10,20],"exhaust_flow_kg_s":[.1]*4,"scr_in_temp_c":[200]*4})
    f=trailing_features(d,windows=(2,))
    assert f.iloc[2]["dpf_dp_kpa_mean_2"]==10

def test_rolling_algorithms_match():
    x=np.random.default_rng(2).normal(size=200)
    expected=rolling_prefix(x,10)
    assert np.allclose(rolling_naive(x,10),expected)
    assert np.allclose(rolling_streaming(x,10),expected)

def test_schema_validation():
    d=pd.DataFrame({"run_id":["r","r"],"timestamp_s":[0,1],"exhaust_flow_kg_s":[.1,.2],"dpf_dp_kpa":[1,2],"scr_in_temp_c":[200,210],"nox_in_ppm":[100,110],"nox_out_ppm":[20,22]})
    out,report=validate_frame(d)
    assert len(out)==2 and report["runs"]==1
