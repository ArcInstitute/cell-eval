import anndata as ad
import numpy as np
import pytest

from cell_eval import PerturbationAnndataPair
from cell_eval.metrics import pearson_delta


def test_pearson_delta_preserves_direction():
    real = ad.AnnData(np.array([[4.0, 4.0, 4.0], [1.0, 5.0, 6.0]]))
    pred = ad.AnnData(np.array([[5.0, 3.0, 6.0], [8.0, 2.0, 4.0]]))
    for data in (real, pred):
        data.obs["target"] = ["ctrl", "pert"]

    pair = PerturbationAnndataPair(
        real=real, pred=pred, pert_col="target", control_pert="ctrl"
    )
    # Relative to their own controls, the changes are [-3, 1, 2] and [3, -1, -2].
    assert pearson_delta(pair) == pytest.approx({"pert": -1.0})
