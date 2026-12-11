import numpy as np
from emissionguard.benchmark import rolling_naive, rolling_prefix, rolling_streaming

def test_all_rolling_implementations_agree_for_partial_windows():
    x=np.array([1.,2.,3.,4.,5.])
    expected=np.array([1.,1.5,2.,3.,4.])
    assert np.allclose(rolling_naive(x,3),expected)
    assert np.allclose(rolling_prefix(x,3),expected)
    assert np.allclose(rolling_streaming(x,3),expected)
