import pytest
import torch

import lineagevi as lvi

# Tests are tiny; keep them from grabbing every core.
torch.set_num_threads(2)

FAST = dict(epochs_vae=15, epochs_velocity=15, batch_size=128)


@pytest.fixture()
def adata():
    return lvi.datasets.simulate(n_cells=300, n_genes=60, n_programs=6, k=12)


@pytest.fixture(scope="module")
def trained():
    """A small trained model, shared by the read-only tests of a module."""
    data = lvi.datasets.simulate(n_cells=300, n_genes=60, n_programs=6, k=12)
    model = lvi.LineageVI(data, n_hidden=32, cluster_key="stage", device="cpu")
    model.fit(**FAST)
    model.annotate()
    return model
