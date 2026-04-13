import pytest
import numpy as np

# SOVEREIGN CONSTANTS
E_HAL_THRESHOLD = 5e-5
PHOTONIC_BASELINE = 0.1

def e_hal_passivity_audit(q1, p1, q2, p2):
    """
    Python parity implementation of the Rust kernel's E_hal audit.
    """
    actual_work = (p1**2 + q1**2) / 2.0
    predicted_energy = np.sin(actual_work)
    
    residual = np.abs(np.abs(predicted_energy) - np.abs(actual_work))
    work_discrepancy = np.abs(residual - PHOTONIC_BASELINE)
    
    return work_discrepancy > E_HAL_THRESHOLD

def test_e_hal_parity_stable():
    # Stable Keplerian case
    assert not e_hal_passivity_audit(1.0, 0.0, 0.99, 0.1)

def test_e_hal_parity_manoeuvre():
    # Large work discrepancy (Injection)
    assert e_hal_passivity_audit(1.0, 0.0, 1.0, 2.0)
