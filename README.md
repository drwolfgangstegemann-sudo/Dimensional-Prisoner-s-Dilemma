# Dimensional-Prisoner-s-Dilemma
Dimensional Prisoner’s Dilemma – Python simulations of a novel game-theoretic model where cooperation emerges as a rational equilibrium through reflexivity (μ₃) and contextual coherence (κ₄). Includes both payoff analysis and a multi-agent reinforcement learning demo.

# Dimensional Prisoner's Dilemma Simulation

This repository contains the Python implementation of the **dimensional extension of the Prisoner’s Dilemma**, as introduced in my paper:

**Wolfgang Stegemann (2025).**  
*Dimensional Mathematics: An Axiomatic Extension of Epistemic Relativity*   
[https://doi.org/10.5281/zenodo.16911643)

---

## ✨ Overview
The classical Prisoner’s Dilemma (PD) predicts defection as the dominant strategy (T > R > P > S).  
In this project, I introduce additional **dimensional operators**:

- **σ₂ (systematic derivation)**  
- **μ₃ (reflexivity)**  
- **κ₄ (contextual coherence)**  

These extend the classical payoff structure by epistemic and contextual factors.  
The extended utility function is:

\[
U_C = R + \alpha \cdot \Delta \mu + \beta \cdot \Delta \kappa(\theta)
\]

Cooperation becomes rationally stable if:

\[
U_C \geq T
\]

---

## 🚀 Usage

### Requirements
- Python 3.9+
- `numpy`
- `matplotlib`

Install with:
```bash
pip install -r requirements.txt
