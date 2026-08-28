# Related Work — Short-Burst Adaptive Mapping (SBAM)

Literature relevant to the SBAM design document
(`Short-Burst Adaptive Mapping and Transition-Path Discovery for High-Dimensional Molecular Dynamics.md`).
Each entry carries a one-line note on how it relates. Add new finds under the
matching section; unsorted finds go in **To triage** at the bottom.

## 1. Committor estimation from short trajectories (DGA and kin)

The direct antecedents of SBAM §6–§7 (stopped-process Feynman–Kac / Bellman
relation, fitted from short unbiased trajectories).

- E. H. Thiede, D. Giardina, J. Weare, A. R. Dinner.
  *Galerkin approximation of dynamical quantities using trajectory data.*
  J. Chem. Phys. 150, 244111 (2019). doi:10.1063/1.5063730
  — The DGA paper. SBAM §6–7 with a linear basis; solves the projected
  Bellman equation directly (no TD iteration), which sidesteps the
  off-policy/deadly-triad issue.
- J. Strahan, A. Antoszewski, C. Lorpaiboon, B. P. Vani, J. Weare, A. R. Dinner.
  *Long-time-scale predictions from short-trajectory data: a benchmark analysis
  of the trp-cage miniprotein.* J. Chem. Theory Comput. 17, 2948 (2021).
  doi:10.1021/acs.jctc.0c00933
  — DGA at protein scale; the empirical benchmark SBAM would be compared against.
- J. Strahan, J. Finkel, A. R. Dinner, J. Weare.
  *Predicting rare events using neural networks and short-trajectory data.*
  J. Comput. Phys. 488, 112152 (2023). doi:10.1016/j.jcp.2023.112152
  — Neural DGA: replaces the linear basis with a network; the closest published
  method to SBAM Phase 1.
- J. Strahan, S. C. Guo, C. Lorpaiboon, A. R. Dinner, J. Weare.
  *Inexact iterative numerical linear algebra for neural network-based spectral
  estimation and rare-event prediction.* J. Chem. Phys. 159, 014110 (2023).
  doi:10.1063/5.0151309
  — Stabilizes the fixed-point iteration for neural value functions; directly
  relevant to SBAM §37 "self-reinforcing value-function errors".

## 2. Neural committor solvers (PDE / variational route)

Learn q by minimizing a variational objective for the backward Kolmogorov
equation, rather than from trajectory data.

- Q. Li, B. Lin, W. Ren. *Computing committor functions for the study of rare
  events using deep learning.* J. Chem. Phys. 151, 054112 (2019).
  doi:10.1063/1.5110439
- Y. Khoo, J. Lu, L. Ying. *Solving for high-dimensional committor functions
  using artificial neural networks.* Res. Math. Sci. 6, 1 (2019).
  doi:10.1007/s40687-018-0160-2
- P. Kang, E. Trizio, M. Parrinello. *Computing the committor with the committor
  to study the transition state ensemble.* Nat. Comput. Sci. 4, 451 (2024).
  doi:10.1038/s43588-024-00645-0
  — Self-consistent committor iteration + transition-state sampling; overlaps
  SBAM §34 (transition-state refinement).

## 3. Active learning / adaptive sampling driven by the committor

SBAM §21–22 (search policy, uncertainty term, diversity batch).

- G. M. Rotskoff, E. Vanden-Eijnden. *Active importance sampling for variational
  objectives dominated by rare events.* Proc. MSML 2021 (PMLR 145).
  arXiv:2008.06334
- G. M. Rotskoff, A. R. Mitchell, E. Vanden-Eijnden. *Active learning of the
  committor for rare-event dynamics.* (See also arXiv:2108.05605.)
  — Committor-uncertainty-driven placement of new sampling; SBAM's
  U-term with a variational estimator underneath.

## 4. Adaptive sampling with MSMs / RL framing

SBAM §9 (adaptive launching) and §21 (scoring) as previously published policies.

- Z. Shamsi, K. J. Cheng, D. Shukla. *Reinforcement learning based adaptive
  sampling: REAPing rewards by exploring protein conformational landscapes.*
  J. Phys. Chem. B 122, 8386 (2018). doi:10.1021/acs.jpcb.8b06521
- A. Pérez, P. Herrera-Nieto, S. Doerr, G. De Fabritiis. *AdaptiveBandit: a
  multi-armed bandit framework for adaptive sampling in molecular simulations.*
  J. Chem. Theory Comput. 16, 4685 (2020). doi:10.1021/acs.jctc.0c00205
  — Bandit treatment of the exploration/exploitation coefficients SBAM leaves
  as free constants (α, β, γ, η, ζ).
- M. I. Zimmerman, G. R. Bowman. *FAST conformational searches by balancing
  exploration/exploitation trade-offs.* J. Chem. Theory Comput. 11, 5747 (2015).
  doi:10.1021/acs.jctc.5b00737
  — Directed adaptive search with a reward + novelty score; SBAM's P + N terms.
- R. Harada, A. Kitao. *Parallel cascade selection molecular dynamics (PaCS-MD)
  to generate conformational transition pathway.* J. Chem. Phys. 139, 035103
  (2013). doi:10.1063/1.4813023
  — Short-burst greedy selection toward a target; the PathGennie/Trails-MD
  ancestral scheme.

## 5. Weighted ensemble and history-augmented MSMs

SBAM §23 (isocommittor layers ≈ WE bins along q) and §25 (kinetic graph).

- G. A. Huber, S. Kim. *Weighted-ensemble Brownian dynamics simulations for
  protein association reactions.* Biophys. J. 70, 97 (1996).
  doi:10.1016/S0006-3495(96)79552-8
- M. C. Zwier et al. *WESTPA: an interoperable, highly scalable software package
  for weighted ensemble simulation and analysis.* J. Chem. Theory Comput. 11,
  800 (2015). doi:10.1021/ct5010615
- J. Copperman, D. M. Zuckerman. *Accelerated estimation of long-timescale
  kinetics from weighted ensemble simulation via non-Markovian "microbin"
  analysis.* J. Chem. Theory Comput. 16, 6763 (2020).
  doi:10.1021/acs.jctc.0c00273
  — haMSM: tabular committor/flux estimates from short WE segments; the
  closest existing realization of a *tabular* SBAM (see below).
- T. J. H. Hill relation context: D. Aristoff, D. M. Zuckerman. *Optimizing
  weighted ensemble sampling of steady states.* Multiscale Model. Simul. 18,
  646 (2020). doi:10.1137/18M1212100
  — Optimal WE binning is committor-based; theoretical support for
  committor-binned WE (SBAM §23 on Trails-MD's WE).

## 6. Transition path theory (foundations)

SBAM §4–5 definitions (committor, reactive flux, transition tubes).

- W. E, E. Vanden-Eijnden. *Towards a theory of transition paths.*
  J. Stat. Phys. 123, 503 (2006). doi:10.1007/s10955-005-9003-9
- P. Metzner, C. Schütte, E. Vanden-Eijnden. *Transition path theory for Markov
  jump processes.* Multiscale Model. Simul. 7, 1192 (2009). doi:10.1137/070699500
  — Discrete-state TPT: the committor linear system used by the tabular variant.
- E. Vanden-Eijnden. *Transition path theory.* In: Computer Simulations in
  Condensed Matter, Springer LNP 703 (2006).

## 7. Learned collective variables / representations

SBAM §3 (the map φ) and Step 1 of the round (representation update).

- D. Wang, P. Tiwary. *State predictive information bottleneck.*
  J. Chem. Phys. 154, 134111 (2021). doi:10.1063/5.0038198
  — SPIB; implemented in both PathGennie (`pathgennie/cv/spib.py`) and
  Trails-MD (`trails_md/spaces/spib.py`).
- L. Bonati, G. Piccini, M. Parrinello. *Deep learning the slow modes for
  rare events sampling (Deep-TICA).* PNAS 118, e2113533118 (2021).
  doi:10.1073/pnas.2113533118
- A. Mardt, L. Pasquali, H. Wu, F. Noé. *VAMPnets for deep learning of
  molecular kinetics.* Nat. Commun. 9, 5 (2018). doi:10.1038/s41467-017-02388-1
- G. Pérez-Hernández et al. *Identification of slow molecular order parameters
  for Markov model construction (TICA).* J. Chem. Phys. 139, 015102 (2013).
  doi:10.1063/1.4811489
- D. Branduardi, F. L. Gervasio, M. Parrinello. *From A to B in free energy
  space (path collective variables).* J. Chem. Phys. 126, 054103 (2007).
  doi:10.1063/1.2432340
  — The s/z path CVs implemented in PathGennie's `pathrefinement/`.

## 8. Reweighting adaptively-sampled data

SBAM §25 (discovery graph vs. kinetic graph).

- S. Kania, R. J. Webber, G. Simpson, D. Aristoff, D. M. Zuckerman.
  *Randomized iterative trajectory reweighting for steady-state distributions
  without discretization error.* PNAS 123, e2529246123 (2026).
  — RiteWeight; implemented in Trails-MD (`trails_md/analysis/riteweight.py`).
- H. Wu, F. Noé. *Variational approach for learning Markov processes from
  time series data (VAMP).* J. Nonlinear Sci. 30, 23 (2020).
  doi:10.1007/s00332-019-09567-y

## 9. Software frameworks

- M. Hoffmann et al. *Deeptime: a Python library for machine learning
  dynamical models from time series data.* Mach. Learn.: Sci. Technol. 3,
  015009 (2022). doi:10.1088/2632-2153/ac3de0
  — Backend of Trails-MD's MSM/TICA/TVAE stack; has `committor_forward` for
  the tabular variant.
- D. W. H. Swenson et al. *OpenPathSampling* (TPS/TIS). J. Chem. Theory
  Comput. 15, 813 & 837 (2019). doi:10.1021/acs.jctc.8b00626 / 10.1021/acs.jctc.8b00627
  — Bridged by PathGennie's `sampling/path_sampling.py`.

## To triage

(Add future finds here with a one-line relevance note before filing them above.)
