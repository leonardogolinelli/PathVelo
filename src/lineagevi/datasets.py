"""Synthetic data with known ground-truth velocity, for tests and quick demos."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.spatial import cKDTree


def simulate(
    n_cells: int = 600,
    n_genes: int = 120,
    n_programs: int = 8,
    *,
    induced_fraction: float = 0.5,
    k: int = 20,
    noise: float = 0.02,
    seed: int = 0,
) -> AnnData:
    """Simulate cells along one trajectory with splicing kinetics.

    Genes are grouped into programs that switch on one after another along
    latent time; a fraction ``induced_fraction`` of the programs is switched on
    and the rest switched off. Unspliced and spliced abundances follow the
    analytic solution of

    .. math::
        \\dot u = \\alpha - \\beta u, \\qquad \\dot s = \\beta u - \\gamma s

    with gene-specific rates, plus Gaussian noise.

    Returns
    -------
    AnnData that can be passed straight to :class:`lineagevi.LineageVI`:
    ``layers['Mu']``/``['Ms']``, the program mask in ``varm['mask']``, program
    names in ``uns['terms']`` and neighbours in ``obsm['knn_indices']``. The
    ground truth is kept in ``obs['time']``, ``obs['stage']`` (four consecutive
    time bins), ``layers['true_velocity']`` (spliced) and
    ``layers['true_velocity_u']`` (unspliced).
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0, 10, n_cells))

    program_of_gene = np.arange(n_genes) % n_programs
    onset = np.linspace(0.5, 7.5, n_programs)[program_of_gene] + rng.normal(0, 0.2, n_genes)
    # Spread the induced programs evenly along the trajectory; the rest are repressed.
    steps = np.floor(np.arange(n_programs + 1) * induced_fraction)
    induced = (np.diff(steps) > 0)[program_of_gene][None, :]
    alpha = rng.uniform(1.0, 3.0, n_genes)
    beta = rng.uniform(0.8, 1.5, n_genes)
    gamma = rng.uniform(0.3, 0.7, n_genes)

    tau = np.clip(time[:, None] - onset[None, :], 0, None)
    decay_u, decay_s = np.exp(-beta * tau), np.exp(-gamma * tau)
    u_steady, s_steady = alpha / beta, alpha / gamma
    mix = alpha / (gamma - beta) * (decay_s - decay_u)
    u_on, s_on = u_steady * (1 - decay_u), s_steady * (1 - decay_s) + mix
    u_off, s_off = u_steady * decay_u, s_steady * decay_s - mix
    u = np.where(induced, u_on, u_off)
    s = np.where(induced, s_on, s_off)
    true_velocity = beta * u - gamma * s
    transcribed = np.where(induced, tau > 0, tau == 0)
    true_velocity_u = np.where(transcribed, alpha, 0.0) - beta * u

    u = np.clip(u + rng.normal(0, noise, u.shape), 0, None)
    s = np.clip(s + rng.normal(0, noise, s.shape), 0, None)

    mask = np.zeros((n_genes, n_programs), dtype=np.int8)
    mask[np.arange(n_genes), program_of_gene] = 1
    # Some genes sit in a second program, as in real annotations.
    shared = rng.choice(n_genes, n_genes // 5, replace=False)
    mask[shared, rng.integers(0, n_programs, len(shared))] = 1

    stage = pd.Categorical.from_codes(
        np.minimum((time / 2.5).astype(int), 3), categories=["early", "mid", "late", "end"]
    )
    adata = AnnData(
        X=(u + s).astype(np.float32),
        obs=pd.DataFrame(
            {"time": time, "stage": stage}, index=[f"cell_{i}" for i in range(n_cells)]
        ),
        var=pd.DataFrame(index=[f"gene_{j}" for j in range(n_genes)]),
        layers={
            "Mu": u.astype(np.float32),
            "Ms": s.astype(np.float32),
            "true_velocity": true_velocity.astype(np.float32),
            "true_velocity_u": true_velocity_u.astype(np.float32),
        },
    )
    adata.varm["mask"] = mask
    adata.uns["terms"] = [f"program_{p}" for p in range(n_programs)]
    _, neighbors = cKDTree(adata.X).query(adata.X, k=k + 1)
    adata.obsm["knn_indices"] = neighbors[:, 1:].astype(np.int64)
    return adata
