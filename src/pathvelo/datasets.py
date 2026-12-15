"""Synthetic data with known ground-truth velocity, for tests and quick demos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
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
    raw_counts: bool = False,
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
    AnnData that can be passed straight to :class:`pathvelo.PathVelo`:
    ``layers['Mu']``/``['Ms']``, the program mask in ``varm['mask']``, program
    names in ``uns['terms']`` and neighbours in ``obsm['knn_indices']``. The
    ground truth is kept in ``obs['time']``, ``obs['stage']`` (four consecutive
    time bins), ``layers['true_velocity']`` (spliced) and
    ``layers['true_velocity_u']`` (unspliced). When ``raw_counts=True``, also
    populates integer Poisson ``layers['unspliced']`` and ``layers['spliced']``
    for testing :func:`pathvelo.pp.preprocess`.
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
    layers: dict[str, object] = {
        "Mu": u.astype(np.float32),
        "Ms": s.astype(np.float32),
        "true_velocity": true_velocity.astype(np.float32),
        "true_velocity_u": true_velocity_u.astype(np.float32),
    }
    if raw_counts:
        layers["unspliced"] = sp.csr_matrix(rng.poisson(10.0 * u).astype(np.float32))
        layers["spliced"] = sp.csr_matrix(rng.poisson(10.0 * s).astype(np.float32))

    adata = AnnData(
        X=(u + s).astype(np.float32),
        obs=pd.DataFrame(
            {"time": time, "stage": stage}, index=[f"cell_{i}" for i in range(n_cells)]
        ),
        var=pd.DataFrame(index=[f"gene_{j}" for j in range(n_genes)]),
        layers=layers,
    )
    adata.varm["mask"] = mask
    adata.uns["terms"] = [f"program_{p}" for p in range(n_programs)]
    _, neighbors = cKDTree(adata.X).query(adata.X, k=k + 1)
    adata.obsm["knn_indices"] = neighbors[:, 1:].astype(np.int64)
    return adata


def simulate_labeling(
    n_cells: int = 600,
    n_genes: int = 120,
    n_programs: int = 8,
    *,
    induced_fraction: float = 0.5,
    pulse_times: tuple[float, ...] = (0.5, 1.0, 2.0),
    capture_efficiency: float = 0.6,
    k: int = 20,
    noise: float = 0.02,
    raw_counts: bool = False,
    seed: int = 0,
) -> AnnData:
    """Simulate cells along a trajectory with metabolic pulse-labelling kinetics.

    Total RNA follows :math:`\\dot r = \\alpha(t) - \\gamma r`, while newly
    synthesised RNA captured during a metabolic pulse of duration :math:`t_L`
    follows the exact closed-form pulse solution

    .. math::
        n(t_L) = c_g\\,\\frac{\\alpha(t)}{\\gamma}\\,(1 - e^{-\\gamma t_L}).

    Returns an :class:`anndata.AnnData` ready for
    ``PathVelo(adata, mode='labeling', batch_key='pulse_condition',
    labeling_time_key='labeling_time')``
    with ``layers['Mn']`` (new RNA), ``layers['Mt']`` (total RNA),
    ``obs['labeling_time']``, ``obs['pulse_condition']`` (categorical pulse-duration
    batch label, with ``knn_indices`` computed strictly within each pulse duration),
    ``obs['time']``, ``obs['stage']`` and ``layers['true_velocity']``.

    When ``raw_counts=True``, also populates integer Poisson ``layers['new']`` and
    ``layers['total']`` (with ``new <= total``) for testing
    ``pathvelo.pp.preprocess(adata, ..., mode='labeling', batch_key='pulse_condition')``.
    """
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0, 10, n_cells))
    pulse_arr = np.asarray(pulse_times, dtype=float)
    t_lab = rng.choice(pulse_arr, size=n_cells)

    program_of_gene = np.arange(n_genes) % n_programs
    onset = np.linspace(0.5, 7.5, n_programs)[program_of_gene] + rng.normal(0, 0.2, n_genes)
    steps = np.floor(np.arange(n_programs + 1) * induced_fraction)
    induced = (np.diff(steps) > 0)[program_of_gene][None, :]
    alpha_on = rng.uniform(1.0, 3.0, n_genes)
    gamma = rng.uniform(0.3, 0.8, n_genes)
    c_eff = rng.uniform(0.7 * capture_efficiency, min(1.0, 1.3 * capture_efficiency), n_genes)

    tau = np.clip(time[:, None] - onset[None, :], 0, None)
    decay = np.exp(-gamma * tau)
    r_steady = alpha_on / gamma
    r_on = r_steady * (1.0 - decay)
    r_off = r_steady * decay
    r = np.where(induced, r_on, r_off)

    active = np.where(induced, tau > 0, tau == 0)
    alpha_cell = np.where(active, alpha_on[None, :], 0.0)
    true_velocity = alpha_cell - gamma[None, :] * r
    new_rna = (
        c_eff[None, :]
        * (alpha_cell / gamma[None, :])
        * (1.0 - np.exp(-gamma[None, :] * t_lab[:, None]))
    )

    r_noisy = np.clip(r + rng.normal(0, noise, r.shape), 0, None)
    n_noisy = np.clip(new_rna + rng.normal(0, noise * 0.5, new_rna.shape), 0, None)

    mask = np.zeros((n_genes, n_programs), dtype=np.int8)
    mask[np.arange(n_genes), program_of_gene] = 1
    shared = rng.choice(n_genes, n_genes // 5, replace=False)
    mask[shared, rng.integers(0, n_programs, len(shared))] = 1

    stage = pd.Categorical.from_codes(
        np.minimum((time / 2.5).astype(int), 3), categories=["early", "mid", "late", "end"]
    )
    uniq_pulses = sorted({float(x) for x in pulse_arr})
    pulse_condition = pd.Categorical(
        [f"pulse_{t:g}h" for t in t_lab],
        categories=[f"pulse_{t:g}h" for t in uniq_pulses],
    )
    layers: dict[str, object] = {
        "Mn": n_noisy.astype(np.float32),
        "Mt": r_noisy.astype(np.float32),
        "true_velocity": true_velocity.astype(np.float32),
        "true_alpha": alpha_cell.astype(np.float32),
    }
    if raw_counts:
        old_mean = np.clip(r - new_rna, 0.0, None)
        new_cnt = rng.poisson(12.0 * np.clip(new_rna, 0.0, None)).astype(np.float32)
        old_cnt = rng.poisson(12.0 * old_mean).astype(np.float32)
        layers["new"] = sp.csr_matrix(new_cnt)
        layers["total"] = sp.csr_matrix(new_cnt + old_cnt)

    adata = AnnData(
        X=r_noisy.astype(np.float32),
        obs=pd.DataFrame(
            {
                "time": time,
                "stage": stage,
                "labeling_time": t_lab.astype(np.float32),
                "pulse_condition": pulse_condition,
            },
            index=[f"cell_{i}" for i in range(n_cells)],
        ),
        var=pd.DataFrame(index=[f"gene_{j}" for j in range(n_genes)]),
        layers=layers,
    )
    adata.varm["mask"] = mask
    adata.uns["terms"] = [f"program_{p}" for p in range(n_programs)]

    # Build neighbour indices strictly within each pulse duration so pulse lengths do not mix.
    knn = np.empty((n_cells, k), dtype=np.int64)
    cond_arr = np.asarray(pulse_condition)
    for cond in pulse_condition.categories:
        idx = np.flatnonzero(cond_arr == cond)
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            knn[idx[0]] = idx[0]
            continue
        k_query = min(k + 1, len(idx))
        _, loc_nb = cKDTree(adata.X[idx]).query(adata.X[idx], k=k_query)
        loc_nb = np.atleast_2d(loc_nb)
        for row_pos, cell_i in enumerate(idx):
            others = idx[loc_nb[row_pos][loc_nb[row_pos] != row_pos]][:k]
            if len(others) < k:
                pad = np.full(k - len(others), cell_i, dtype=np.int64)
                others = np.concatenate([others, pad])
            knn[cell_i] = others
    adata.obsm["knn_indices"] = knn
    return adata
