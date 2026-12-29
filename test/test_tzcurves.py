import math as m

import numpy as np

from openpile.utils.tz_curves import api_sand


def test_api_sand_full_friction_at_a_tenth_of_an_inch():
    z, t = api_sand(sig=50, delta=28, output_length=15)

    assert all(np.diff(z) > 0)
    assert max(t) > 0
    assert m.isclose(np.interp(0.00254, z, t), max(t), rel_tol=1e-5)
    assert m.isclose(np.interp(0.00127, z, t), 0.5 * max(t), rel_tol=1e-5)
