import numpy as np
from emissionguard.features import apparent_efficiency

def test_efficiency_vectorized_contract():
    eta, valid=apparent_efficiency([500, 200, 0], [100, 220, 0])
    assert np.allclose(eta[:2],[80,-10])
    assert np.isnan(eta[2])
    assert valid.tolist()==[True,True,False]
