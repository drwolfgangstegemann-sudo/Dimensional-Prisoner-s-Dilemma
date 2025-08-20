"""
Dimensional Prisoner's Dilemma Simulation
----------------------------------------
A reference implementation for the dimensional mathematics extension of the
Prisoner's Dilemma with reflexive (μ3) and contextual (κ4) operators.

Core model
~~~~~~~~~~
ΔU_i = E[u_i(C)] - E[u_i(D)] + α * (2*e_i - 1) + β * θ

- E[u_i(·)]  : Expected classical payoff difference against opponent's mix p_j
- e_i        : Reflexive expectation of the opponent's cooperation, updated by
               a contraction map (expectation congruence)
- θ          : Context coherence parameter (e.g., norm strength, institutional
               embedding). θ ∈ [0, 1] by convention, but not required
- α, β       : Nonnegative weights for reflexivity and context

Dynamics
~~~~~~~~
We use logistic best response with inverse temperature λ > 0.
Expectations update via e_i <- (1-η) * e_i + η * p_j with 0 < η ≤ 1.

This file provides:
- simulate(...)  : Fixed-point iteration for p and e
- trajectory(...) : One-run evolution of p over time (for plotting)
- grid sweeps    : Helpers to build parameter grids for figures or CSV export

The defaults implement a standard PD: T=5, R=3, P=1, S=0.

Author: (c) 2025
License: MIT
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional, Callable
import numpy as np

# --- Base PD payoffs (classical, ontic invariants) ---
T, R, P, S = 5.0, 3.0, 1.0, 0.0

@dataclass
class SimResult:
    p_final: Tuple[float, float]
    e_final: Tuple[float, float]
    iterations: int
    converged: bool

# --- Utility difference ΔU_i = U(C) - U(D) ----------------------------------

def deltaU(p_j: float, e_i: float, alpha: float, beta: float, theta: float) -> float:
    """Compute utility difference for player i against opponent j.

    Parameters
    ----------
    p_j : float
        Opponent's cooperation probability
    e_i : float
        Player i's reflexive expectation of opponent's cooperation
    alpha : float
        Weight for reflexivity μ3
    beta : float
        Weight for context κ4
    theta : float
        Context coherence parameter
    """
    # Classical expected payoff difference E[u(C)] - E[u(D)]
    base = p_j * (R - T) + (1.0 - p_j) * (S - P)
    # Reflexive congruence (centered at 0 when e_i = 0.5)
    reflex = alpha * (2.0 * e_i - 1.0)
    # Contextual coherence bonus (could be generalized to θ-dependent forms)
    context = beta * theta
    return base + reflex + context

# --- Iterative best-response dynamics ---------------------------------------

def simulate(
    alpha: float = 1.0,
    beta: float = 1.0,
    theta: float = 0.5,
    lam: float = 3.0,
    eta: float = 0.2,
    p0: Tuple[float, float] = (0.5, 0.5),
    e0: Tuple[float, float] = (0.5, 0.5),
    max_iter: int = 500,
    tol: float = 1e-8,
    seed: Optional[int] = None,
) -> SimResult:
    """Run logistic best-response dynamics with reflexive expectation updates.

    Returns
    -------
    SimResult
        p_final: (p1, p2), e_final: (e1, e2), number of iterations, converged flag
    """
    if seed is not None:
        np.random.seed(seed)
    p1, p2 = p0
    e1, e2 = e0
    for it in range(max_iter):
        dU1 = deltaU(p2, e1, alpha, beta, theta)
        dU2 = deltaU(p1, e2, alpha, beta, theta)
        # Logistic best response
        new_p1 = 1.0 / (1.0 + np.exp(-lam * dU1))
        new_p2 = 1.0 / (1.0 + np.exp(-lam * dU2))
        # Contractive expectation updates
        new_e1 = (1.0 - eta) * e1 + eta * new_p2
        new_e2 = (1.0 - eta) * e2 + eta * new_p1
        # Convergence check (∞-norm)
        delta = max(
            abs(new_p1 - p1), abs(new_p2 - p2), abs(new_e1 - e1), abs(new_e2 - e2)
        )
        p1, p2, e1, e2 = new_p1, new_p2, new_e1, new_e2
        if delta < tol:
            return SimResult((p1, p2), (e1, e2), it + 1, True)
    return SimResult((p1, p2), (e1, e2), max_iter, False)

# --- Trajectory for plotting -------------------------------------------------

def trajectory(
    alpha: float = 1.0,
    beta: float = 2.0,
    theta: float = 0.9,
    lam: float = 3.0,
    eta: float = 0.2,
    steps: int = 100,
    p_init: Tuple[float, float] = (0.5, 0.5),
    e_init: Tuple[float, float] = (0.5, 0.5),
):
    """Generate a single trajectory of cooperation probabilities over time.

    Returns
    -------
    P1, P2 : np.ndarray
        Sequences of cooperation probabilities for players 1 and 2
    """
    p1, p2 = p_init
    e1, e2 = e_init
    P1, P2 = [p1], [p2]
    for _ in range(steps):
        dU1 = deltaU(p2, e1, alpha, beta, theta)
        dU2 = deltaU(p1, e2, alpha, beta, theta)
        p1 = 1.0 / (1.0 + np.exp(-lam * dU1))
        p2 = 1.0 / (1.0 + np.exp(-lam * dU2))
        e1 = (1.0 - eta) * e1 + eta * p2
        e2 = (1.0 - eta) * e2 + eta * p1
        P1.append(p1)
        P2.append(p2)
    return np.array(P1), np.array(P2)

# --- Parameter sweeps (helpers) ---------------------------------------------

def sweep_alpha_theta(
    alphas: np.ndarray,
    thetas: np.ndarray,
    beta: float,
    lam: float = 3.0,
    eta: float = 0.2,
) -> np.ndarray:
    """Return grid of avg cooperation p* for a grid of α and θ at fixed β."""
    G = np.zeros((len(thetas), len(alphas)))
    for i, th in enumerate(thetas):
        for j, al in enumerate(alphas):
            res = simulate(alpha=al, beta=beta, theta=th, lam=lam, eta=eta)
            G[i, j] = 0.5 * (res.p_final[0] + res.p_final[1])
    return G


def sweep_alpha_beta(
    alphas: np.ndarray,
    betas: np.ndarray,
    theta: float,
    lam: float = 3.0,
    eta: float = 0.2,
) -> np.ndarray:
    """Return grid of avg cooperation p* for a grid of α and β at fixed θ."""
    G = np.zeros((len(betas), len(alphas)))
    for i, b in enumerate(betas):
        for j, a in enumerate(alphas):
            res = simulate(alpha=a, beta=b, theta=theta, lam=lam, eta=eta)
            G[i, j] = 0.5 * (res.p_final[0] + res.p_final[1])
    return G

# --- Minimal demo when executed as a script ---------------------------------
if __name__ == "__main__":
    # Baseline sanity check: no reflexivity/context → defection
    r0 = simulate(alpha=0.0, beta=0.0, theta=0.0)
    print("Baseline (α=β=0):", r0)

    # Example where context + reflexivity lift cooperation above threshold
    r1 = simulate(alpha=1.0, beta=2.0, theta=0.9)
    print("Coop regime (α=1, β=2, θ=0.9):", r1)

    # Show a short trajectory (values only; plot in a notebook)
    P1, P2 = trajectory(alpha=1.0, beta=2.0, theta=0.9, steps=10)
    print("First 5 steps p1:", np.round(P1[:5], 3))
    print("First 5 steps p2:", np.round(P2[:5], 3))
