import pandas as pd
import numpy as np

from codacore.model import CodaCore
from codacore.datasets import simulate_hts

def test_pandas_integration():
    """Test that CodaCore works with pandas DataFrames and zero imputation."""
    seed = 0
    n = 100
    p = 20
    x, y = simulate_hts(n, p, random_state=seed, zero_replace=False)

    # Introduce some zeros
    x[x < 5] = 0

    # Convert to pandas DataFrame
    x_df = pd.DataFrame(x)

    model = CodaCore(
        random_state=seed,
        objective='binary_classification',
        zero_imputation=True
    )
    model.fit(x_df, y)

    assert 0 in model.get_numerator_parts(0)
    assert 1 in model.get_denominator_parts(0)
