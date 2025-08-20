"""
MARL Demo – Dimensional Prisoner’s Dilemma (two-agent Q-learning)
-----------------------------------------------------------------
Self-contained Python demo (no external environments) to show how the
extended utility with reflexivity (μ3) and context (κ4) can be embedded
in a minimal two-agent RL setup. Uses only numpy + matplotlib.

Key idea
========
- Classical PD payoffs are invariant (T,R,P,S).
- Each agent learns a Q-policy over actions A={C,D} with softmax.
- The *learning reward* is shaped by dimensional operators:
    r_i = u_i(a_i,a_j) + α*(2*e_i-1) + β*θ
  where e_i is an online estimate of opponent cooperation (reflexive congruence),
  updated by a contraction: e_i <- (1-η)*e_i + η*1[a_j==C].

This mirrors the paper’s separation: ontic payoffs u are unchanged; the
epistemic layer (μ3, κ4) acts in the learning objective.

What this file provides
=======================
- simulate_marl(...): runs episodes with two independent Q-learners
- grid_scan(...): sweeps α,β,θ and returns average cooperation rates
- quick_plots(): makes example plots (cooperation over time, heatmap)

Author: 2025  |  License: MIT
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

# --- Classical PD payoffs (ontic invariants) ---
T, R, P, S = 5.0, 3.0, 1.0, 0.0
ACTIONS = [0, 1]  # 0=C, 1=D

# Utility (classical) per player i given joint action (a_i, a_j)
# Returns scalar payoff u_i

def classical_payoff(a_i: int, a_j: int) -> float:
    if a_i == 0 and a_j == 0:  # C,C
        return R
    if a_i == 0 and a_j == 1:  # C,D
        return S
    if a_i == 1 and a_j == 0:  # D,C
        return T
    return P                   # D,D

@dataclass
class MARLConfig:
    episodes: int = 2000
    gamma: float = 0.95
    lr: float = 0.1
    tau: float = 0.5          # softmax temperature
    alpha: float = 1.0        # weight for reflexivity μ3
    beta: float = 1.0         # weight for context κ4
    theta: float = 0.6        # context coherence
    eta: float = 0.2          # contraction for e-update
    seed: int | None = 0

@dataclass
class MARLOutcome:
    coop_rate_1: float
    coop_rate_2: float
    coop_series_1: np.ndarray
    coop_series_2: np.ndarray
    Q1: np.ndarray
    Q2: np.ndarray

# Softmax policy over Q-values

def softmax(q: np.ndarray, tau: float) -> np.ndarray:
    z = (q - q.max()) / max(tau, 1e-8)
    e = np.exp(z)
    return e / e.sum()

# Sample action from policy

def sample_action(q: np.ndarray, tau: float, rng: np.random.Generator) -> int:
    p = softmax(q, tau)
    return int(rng.choice(len(q), p=p))

# One run of two-agent Q-learning with dimensional shaping

def simulate_marl(cfg: MARLConfig) -> MARLOutcome:
    rng = np.random.default_rng(cfg.seed)
    # Two agents, stateless Q with two actions
    Q1 = np.zeros(2)
    Q2 = np.zeros(2)
    e1 = 0.5  # agent 1 estimate of agent 2 cooperation
    e2 = 0.5  # agent 2 estimate of agent 1 cooperation
    coop_hist_1 = []
    coop_hist_2 = []

    for ep in range(cfg.episodes):
        a1 = sample_action(Q1, cfg.tau, rng)
        a2 = sample_action(Q2, cfg.tau, rng)
        # Classical payoffs
        u1 = classical_payoff(a1, a2)
        u2 = classical_payoff(a2, a1)
        # Dimensional shaping in learning objective
        r1 = u1 + cfg.alpha * (2*e1 - 1) + cfg.beta * cfg.theta
        r2 = u2 + cfg.alpha * (2*e2 - 1) + cfg.beta * cfg.theta
        # Q-learning updates (stateless): Q(a) <- (1-lr)Q(a) + lr*(r + γ*max Q)
        Q1[a1] = (1-cfg.lr)*Q1[a1] + cfg.lr*(r1 + cfg.gamma*np.max(Q1))
        Q2[a2] = (1-cfg.lr)*Q2[a2] + cfg.lr*(r2 + cfg.gamma*np.max(Q2))
        # Reflexive expectation updates (contraction toward opponent's cooperation)
        e1 = (1-cfg.eta)*e1 + cfg.eta*(1 if a2==0 else 0)
        e2 = (1-cfg.eta)*e2 + cfg.eta*(1 if a1==0 else 0)
        # Log cooperation
        coop_hist_1.append(1 if a1==0 else 0)
        coop_hist_2.append(1 if a2==0 else 0)

    coop_series_1 = np.array(coop_hist_1)
    coop_series_2 = np.array(coop_hist_2)
    # moving average for readability
    w = 50
    if cfg.episodes >= w:
        coop_series_1 = np.convolve(coop_series_1, np.ones(w)/w, mode='same')
        coop_series_2 = np.convolve(coop_series_2, np.ones(w)/w, mode='same')

    return MARLOutcome(
        coop_rate_1=float(np.mean(coop_hist_1[-200:])),
        coop_rate_2=float(np.mean(coop_hist_2[-200:])),
        coop_series_1=coop_series_1,
        coop_series_2=coop_series_2,
        Q1=Q1,
        Q2=Q2,
    )

# Grid scan over α,β,θ (keeping one fixed) to visualize regimes

def grid_scan(alpha_vals, beta_vals, theta: float, cfg: MARLConfig) -> np.ndarray:
    G = np.zeros((len(beta_vals), len(alpha_vals)))
    for i, b in enumerate(beta_vals):
        for j, a in enumerate(alpha_vals):
            c = MARLConfig(**{**cfg.__dict__, 'alpha': a, 'beta': b, 'theta': theta})
            out = simulate_marl(c)
            G[i, j] = 0.5*(out.coop_rate_1 + out.coop_rate_2)
    return G

# Quick demo plots

def quick_plots():
    cfg = MARLConfig(episodes=4000, alpha=1.0, beta=1.6, theta=0.8, tau=0.4, lr=0.08, eta=0.15)
    out = simulate_marl(cfg)
    fig, ax = plt.subplots(1,2, figsize=(10,4))
    ax[0].plot(out.coop_series_1, label='Agent 1')
    ax[0].plot(out.coop_series_2, label='Agent 2')
    ax[0].set_title('Kooperation (gleitender Mittelwert)')
    ax[0].set_xlabel('Episode')
    ax[0].set_ylabel('P(C)')
    ax[0].legend()

    alphas = np.linspace(0.0, 2.0, 21)
    betas  = np.linspace(0.0, 2.5, 21)
    G = grid_scan(alphas, betas, theta=0.8, cfg=MARLConfig(episodes=1500, tau=0.6, lr=0.1, eta=0.2))
    im = ax[1].imshow(G, origin='lower', aspect='auto',
                      extent=[alphas.min(), alphas.max(), betas.min(), betas.max()])
    ax[1].set_xlabel('α (Reflexivität)')
    ax[1].set_ylabel('β (Kontextgewicht)')
    ax[1].set_title('Kooperationsrate (Durchschnitt)')
    fig.colorbar(im, ax=ax[1], label='avg P(C)')
    fig.suptitle('Dimensionales MARL: μ3 & κ4 stabilisieren Kooperation')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    quick_plots()
