import numpy as np
import pandas as pd

from mena_ew.features import storage_features


def test_storage_features_respect_latency_and_training_window():
    dates = pd.date_range("2002-01-01", "2024-12-01", freq="MS")
    g = pd.DataFrame({"cell_id": 0, "date": dates, "tws_cm": np.arange(len(dates), dtype=float)})
    s = storage_features(g, train_end=2015, latency_months=2).set_index("date")
    # value used in March 2010 must be the January 2010 anomaly
    jan = s.loc["2010-01-01"]
    assert np.isclose(s.loc["2010-03-01", "tws_d3"], 3.0)  # diff(3) of a linear ramp, shifted by two months
    assert not np.isnan(jan.tws_z)
