# Short-Burst Adaptive Mapping and Transition-Path Discovery for High-Dimensional Molecular Dynamics

## 1. Goal

We assume access to a molecular dynamics simulator for a protein. Starting from a molecular configuration or microscopic state, the simulator can be run for a relatively short time, after which the resulting state can be observed.

The goals are:

1. Discover metastable conformational states of the protein.
2. Build a graph describing dynamical connectivity between those states.
3. Find one or more transition pathways from a specified source state to a specified target state.
4. Use the results of short simulations to decide where to launch future simulations.
5. Characterize local dynamics, including contraction, expansion, basin structure, transition regions, and branching regions.
6. Avoid requiring every simulation to run long enough to reach either the source or the target.

The central idea is to treat the molecular dynamics simulator as a **short-burst transition oracle**. Each simulation burst provides one or more samples from the local transition law. These samples are accumulated into a learned model of:

- long-range progress toward the target,
- local transition geometry,
- metastability,
- uncertainty,
- and connectivity between discovered regions.

The algorithm should bias the **allocation of computational effort**, but not necessarily the molecular dynamics itself. Thus, new simulations may be preferentially launched from promising configurations, while each individual burst remains an unbiased realization of the physical dynamics.

---

# 2. State space and simulator model

Let \(\mathcal X\) denote the state space of the molecular dynamics system.

A state is denoted by

\[
x \in \mathcal X.
\]

For inertial molecular dynamics, \(x\) should generally contain at least positions and momenta:

\[
x=(q,p),
\]

where \(q\) denotes molecular coordinates and \(p\) denotes momenta.

If thermostat variables or other auxiliary variables are required to make the dynamics Markovian, they should also be included in \(x\).

The molecular dynamics simulator induces a stochastic or deterministic transition process

\[
X_0=x,\qquad X_t\sim P_t(x,\cdot),
\]

where \(P_t(x,\cdot)\) is the distribution of the state after physical time \(t\), conditional on starting from \(x\).

Even if the underlying dynamics are deterministic, randomness may enter through randomized velocities, thermostats, numerical perturbations, or the ensemble from which the initial state is drawn.

We assume that the framework provides an operation

\[
\operatorname{Burst}(x,h)
\]

which starts from state \(x\) and runs unbiased molecular dynamics for a short physical time \(h>0\).

The output is a state

\[
x' = X_h.
\]

The burst length \(h\) is chosen to be much shorter than a typical rare transition time.

---

# 3. Reduced representation

The full molecular state may have extremely high dimension. Therefore, the learning and search algorithms should normally operate in a reduced representation.

Let

\[
\phi:\mathcal X\rightarrow\mathbb R^d
\]

be a feature map, and define

\[
z=\phi(x).
\]

The vector \(z\in\mathbb R^d\) is called the **search representation**.

Examples include:

- internal coordinates,
- torsion angles,
- contact maps,
- distances between selected residues,
- TICA or VAMP coordinates,
- learned latent coordinates,
- or combinations of physically motivated collective variables.

The simulator itself continues to evolve the full microscopic state \(x\). The representation \(z\) is used for:

- clustering,
- regression,
- uncertainty estimation,
- local geometry estimation,
- and search decisions.

A crucial requirement is that \(z\) should retain enough information about future dynamics. If positions alone are insufficient because momentum matters, the representation should include momentum information or short history.

For example, instead of

\[
z=\phi(q),
\]

one may use

\[
z=\phi(q,p)
\]

or an augmented representation

\[
z_t=(\phi(q_t),\phi(q_{t-\Delta}),\ldots).
\]

---

# 4. Source and target sets

Suppose we initially know two metastable regions:

- a source region \(A\subset\mathcal X\),
- a target region \(B\subset\mathcal X\).

The algorithm is interested in trajectories that reach \(B\) before returning to \(A\).

Define the first hitting times

\[
\tau_A=\inf\{t\geq 0:X_t\in A\},
\]

and

\[
\tau_B=\inf\{t\geq 0:X_t\in B\}.
\]

The **forward committor** from \(A\) to \(B\) is the function

\[
q(x)
=
\Pr_x[\tau_B<\tau_A].
\]

Thus:

\[
q(x)=0
\]

inside the source basin,

\[
q(x)=1
\]

inside the target basin,

and

\[
0<q(x)<1
\]

for configurations between them.

The committor is the main global progress coordinate used by the source-to-target search.

---

# 5. Why local stability alone is insufficient

A local dynamical classification might attempt to label a point as:

- attracting,
- repelling,
- saddle-like,
- or inside a basin.

This information is useful, but it does not solve the transition-path problem.

For example, a strongly metastable configuration may be an excellent basin but completely irrelevant to reaching the target. Such a region is locally attracting but is a dead end relative to the particular transition \(A\rightarrow B\).

Therefore, we distinguish two kinds of information.

## 5.1 Local geometric information

This answers:

> What happens to nearby perturbations?

Examples:

- Do perturbations contract?
- Do they expand?
- Is there one unstable direction?
- Are there several competing escape directions?

## 5.2 Global navigation information

This answers:

> How likely is this state to reach the target before returning to the source?

This is described by the committor \(q(x)\).

The proposed algorithm learns both.

---

# 6. The short-burst Bellman equation

The key observation is that the committor can be learned without requiring every simulation to reach \(A\) or \(B\).

Let

\[
\tau_{AB}=\min(\tau_A,\tau_B)
\]

be the first time that the trajectory reaches either boundary set.

Choose a burst length \(h>0\), and define the stopped time

\[
\sigma=\min(h,\tau_{AB}).
\]

Then the committor satisfies

\[
q(x)
=
\mathbb E_x[q(X_\sigma)].
\]

The boundary conditions are

\[
q(x)=0\quad\text{for }x\in A,
\]

and

\[
q(x)=1\quad\text{for }x\in B.
\]

This gives a Bellman-style equation.

Suppose a short burst starting from \(x\) produces one of three outcomes.

### Outcome 1: the trajectory reaches \(A\)

Then the correct target value is

\[
Y=0.
\]

### Outcome 2: the trajectory reaches \(B\)

Then the correct target value is

\[
Y=1.
\]

### Outcome 3: the trajectory reaches neither set during the burst

Then the correct target is

\[
Y=q(X_h).
\]

Therefore,

\[
q(x)
=
\mathbb E_x[Y].
\]

This equation is the basis for turning the short-burst simulator into a value-iteration or temporal-difference algorithm.

An important implementation detail is that the simulator should detect whether \(A\) or \(B\) was reached **during** the burst. It is not always sufficient to inspect only the final endpoint, because a trajectory might enter and subsequently leave a basin before time \(h\).

---

# 7. Fitted value iteration using short bursts

Suppose we have a current approximation

\[
q_{\theta_k}(x)
\]

to the committor, parameterized by parameters \(\theta_k\).

The approximation may be:

- a neural network,
- a kernel regressor,
- a Gaussian process,
- a spline model,
- a graph-based value function,
- or another regression model.

For each sampled state \(x_i\), launch \(K_i\) independent short bursts.

Let the result of burst \(j\) be \(X_{ij}\).

Define the target

\[
Y_{ij}^{(k)}
=
\begin{cases}
0,
&
\text{if burst }j\text{ reaches }A,
\\[4pt]
1,
&
\text{if burst }j\text{ reaches }B,
\\[4pt]
q_{\theta_k}(X_{ij}),
&
\text{otherwise}.
\end{cases}
\]

The average target is

\[
\bar Y_i^{(k)}
=
\frac{1}{K_i}
\sum_{j=1}^{K_i}
Y_{ij}^{(k)}.
\]

The next approximation is obtained by regression:

\[
\theta_{k+1}
=
\arg\min_\theta
\sum_i
w_i
\left(
q_\theta(x_i)-\bar Y_i^{(k)}
\right)^2.
\]

The weights \(w_i\) can compensate for uneven sampling or emphasize poorly understood regions.

This is a fitted value-iteration procedure.

---

# 8. Online temporal-difference version

Instead of waiting for complete regression rounds, each short burst can immediately generate a temporal-difference update.

Suppose a burst starts at \(x\) and ends at \(x'\), without hitting either \(A\) or \(B\).

Define the temporal-difference error

\[
\delta
=
q_{\bar\theta}(x')
-
q_\theta(x),
\]

where \(\bar\theta\) is a slowly updated copy of the value-function parameters.

The update attempts to reduce

\[
\delta^2.
\]

If the burst reaches \(B\), define

\[
\delta=1-q_\theta(x).
\]

If the burst reaches \(A\), define

\[
\delta=-q_\theta(x).
\]

Thus the generic target is

\[
Y=
\begin{cases}
0,&\text{hit }A,\\
1,&\text{hit }B,\\
q_{\bar\theta}(x'),&\text{otherwise}.
\end{cases}
\]

The loss is

\[
L_{\mathrm{TD}}
=
\left(q_\theta(x)-Y\right)^2.
\]

The target parameters \(\bar\theta\) should be updated more slowly than \(\theta\). This reduces instability caused by bootstrapping from a value function that is itself changing.

---

# 9. Why adaptive launching does not invalidate the committor

The algorithm may choose simulation starting states adaptively.

For example, it may preferentially launch trajectories from:

- uncertain configurations,
- likely transition states,
- new regions,
- or directions predicted to increase the committor.

This changes the distribution of sampled starting states.

However, the conditional transition law

\[
P_h(x,\cdot)
\]

remains physical, provided each individual molecular dynamics burst is unbiased.

Therefore, adaptive launching does not change the equation

\[
q(x)=\mathbb E[q(X_\sigma)\mid X_0=x].
\]

The main requirement is that the algorithm stores the actual starting state and actual unbiased transition outcome.

Adaptive sampling changes **where information is collected**, not the physical conditional dynamics.

This distinction is central to the framework.

---

# 10. Multi-step temporal-difference learning

One-step updates may propagate information from the target only slowly.

Suppose we observe a chain of short bursts

\[
x_0,x_1,\ldots,x_n.
\]

If none of the first \(n\) bursts reaches \(A\) or \(B\), define the \(n\)-step target

\[
Y^{(n)}
=
q_{\bar\theta}(x_n).
\]

If the trajectory reaches \(B\) before step \(n\), set

\[
Y^{(n)}=1.
\]

If it reaches \(A\), set

\[
Y^{(n)}=0.
\]

Then \(q_\theta(x_0)\) can be trained toward \(Y^{(n)}\).

A mixture of several values of \(n\) can be used to balance:

- short-horizon low-variance updates,
- and longer-horizon propagation of source/target information.

This provides a practical form of temporal-difference learning for the short-burst simulator.

---

# 11. Ensemble value functions and uncertainty

The committor estimate should include uncertainty.

Maintain an ensemble

\[
q^{(1)}(x),\ldots,q^{(M)}(x)
\]

of independently trained value functions.

Define the mean

\[
\hat q(x)
=
\frac{1}{M}
\sum_{m=1}^M q^{(m)}(x),
\]

and the epistemic uncertainty

\[
U_q(x)
=
\operatorname{Var}
\left[
q^{(1)}(x),\ldots,q^{(M)}(x)
\right].
\]

High uncertainty means that the current simulations do not sufficiently determine the source-to-target probability.

This uncertainty should directly influence where new simulations are launched.

---

# 12. Local directional information

The committor tells us how promising a configuration is globally. We also want to know which nearby directions are promising.

Let

\[
z=\phi(x)\in\mathbb R^d.
\]

Choose a direction

\[
u\in\mathbb R^d
\]

with

\[
\|u\|=1.
\]

Assume that the simulation framework provides a physically valid perturbation or lifting operation

\[
\operatorname{Perturb}(x,u,\varepsilon),
\]

where \(\varepsilon>0\) is a perturbation magnitude.

This produces two microscopic states

\[
x^+
=
\operatorname{Perturb}(x,u,\varepsilon),
\]

and

\[
x^-
=
\operatorname{Perturb}(x,-u,\varepsilon).
\]

The local directional derivative of the committor can be estimated as

\[
g(u)
=
\frac{
\hat q(x^+)-\hat q(x^-)
}{2\varepsilon}.
\]

If the representation and perturbation are sufficiently smooth, then

\[
g(u)
\approx
\nabla_z q(z)^T u.
\]

If the learned committor is differentiable, one can also obtain

\[
\nabla_z q(z)
\]

directly by automatic differentiation.

The gradient indicates the direction of increasing probability of reaching \(B\).

However, the search should not always follow this gradient greedily. Multiple pathways and hidden intermediate states require explicit exploration.

---

# 13. Learning local finite-time geometry

We now define a second local model.

For a microscopic state \(x\), define its reduced coordinate

\[
z=\phi(x).
\]

For a burst length \(h\), define the local mean finite-time map

\[
F_h(z)
=
\mathbb E[\phi(X_h)\mid X_0=x].
\]

Strictly speaking, \(F_h\) depends on the microscopic state \(x\), not only \(z\), unless the reduced representation is Markovian. In practice, this dependence should be monitored.

Near \(z\), approximate the map by

\[
F_h(z+\delta)
\approx
F_h(z)+M_h(z)\delta,
\]

where

\[
M_h(z)
\]

is the local finite-time linear response operator.

To estimate its action, choose random directions

\[
u_1,\ldots,u_r.
\]

For each direction \(u_i\), generate paired perturbations \(x_i^+\) and \(x_i^-\).

Run \(K\) bursts from each perturbation.

Let

\[
\bar z_i^+
=
\frac{1}{K}
\sum_{j=1}^K
\phi(X_{ij}^+),
\]

and similarly define

\[
\bar z_i^-.
\]

The directional response is

\[
v_i
=
\frac{
\bar z_i^+-\bar z_i^-
}{2\varepsilon}.
\]

Then approximately

\[
v_i
\approx
M_h(z)u_i.
\]

Let

\[
U=[u_1,\ldots,u_r]
\]

and

\[
V=[v_1,\ldots,v_r].
\]

A regularized estimate is

\[
\widehat M_h
=
VU^T
\left(
UU^T+\lambda I
\right)^{-1},
\]

where \(\lambda\geq0\) is a regularization parameter.

For very high-dimensional \(z\), the full matrix should not be constructed. Instead, retain only the observed matrix-vector products

\[
u_i\mapsto \widehat M_h u_i
\]

and use randomized subspace methods to estimate dominant expanding or contracting directions.

---

# 14. Local drift and noise

The local mean displacement over a burst is

\[
b_h(z)
=
\frac{
F_h(z)-z
}{h}.
\]

This estimates the local direction in which the mean dynamics moves.

The local fluctuation covariance can be estimated as

\[
\Sigma_h(z)
=
\operatorname{Cov}
[
\phi(X_h)-F_h(z)
\mid X_0=x
].
\]

The three objects

\[
b_h(z),\qquad M_h(z),\qquad \Sigma_h(z)
\]

provide a local description of:

- mean motion,
- sensitivity to perturbations,
- and thermal or stochastic variability.

They should not be interpreted as a complete metastability classification by themselves. Instead, they are features attached to each sampled region.

---

# 15. Local growth and contraction

The singular values of \(M_h(z)\) describe finite-time amplification.

If

\[
s_i(M_h)>1,
\]

then perturbations along the corresponding singular direction grow over time \(h\).

If

\[
s_i(M_h)<1,
\]

they contract.

A finite-time growth rate may be defined by

\[
\gamma_i
=
\frac{1}{h}\log s_i(M_h).
\]

Positive \(\gamma_i\) indicates finite-time expansion.

Negative \(\gamma_i\) indicates finite-time contraction.

For non-normal dynamics, singular values are generally more robust than eigenvalues because transient growth may occur even when all eigenvalues suggest asymptotic stability.

---

# 16. Operational classification of sampled configurations

The algorithm should not force every point into a single rigid category. Instead, each configuration or local region receives a vector of attributes.

A useful classification is:

## 16.1 Basin core

Typical properties:

- high local return probability,
- long residence time,
- low uncertainty about basin identity,
- low committor entropy,
- usually contracting local geometry.

## 16.2 Basin interior

The state belongs to a basin but is not necessarily near its deepest core.

Typical properties:

- high probability of returning to the same metastable state,
- low immediate transition probability,
- nonzero local drift toward a basin core.

## 16.3 Transition tube

A region through which source-to-target trajectories pass.

Typical properties:

\[
0<q(x)<1,
\]

substantial reactive probability, and local connectivity toward increasing committor values.

## 16.4 Transition-state candidate

A particularly important transition region.

Typical properties include:

\[
q(x)\approx \frac12,
\]

large sensitivity

\[
\|\nabla q(x)\|,
\]

and often one dominant locally expanding direction.

The local unstable direction is informative but is not required for the definition.

## 16.5 Branching region

A region from which multiple metastable outcomes are plausible.

This will be characterized more naturally using a multi-basin committor vector.

## 16.6 Dead-end metastable basin

A genuinely metastable state that has little probability of reaching the current target.

For example,

\[
q(x)\approx0
\]

even though the region has long residence times.

Such a region should remain in the global metastable map but should receive low priority during a focused \(A\rightarrow B\) search.

## 16.7 Unexplored frontier

A region that is:

- dynamically reachable from known data,
- poorly represented by the current model,
- and sufficiently different from existing metastable states.

These regions should receive exploration budget.

---

# 17. Detecting metastable states

Metastability cannot be inferred solely from a local Jacobian.

A practical operational definition is based on a separation between internal relaxation and escape.

Let \(C\subset\mathcal X\) be a candidate region.

We want

\[
t_{\mathrm{relax}}(C)
\ll
t_{\mathrm{escape}}(C).
\]

Here:

- \(t_{\mathrm{relax}}(C)\) is the timescale on which trajectories started within \(C\) lose memory of their precise initial configuration,
- \(t_{\mathrm{escape}}(C)\) is the typical time before leaving \(C\).

The exact definitions can depend on the simulator and representation.

A practical implementation can use:

1. clustering of sampled configurations,
2. multiple short trajectories from representatives,
3. estimates of return probability,
4. estimates of escape probability at several lag times.

For a lag \(h\), define the retention probability

\[
R_C(h)
=
\Pr[X_h\in C\mid X_0\in C].
\]

A candidate metastable state should have high retention for intermediate lag times while still exhibiting sufficient internal mixing.

When a new cluster repeatedly satisfies these criteria, it is promoted to a metastable basin.

---

# 18. Discovering new metastable states

Initially, only \(A\) and \(B\) may be known.

During adaptive exploration, trajectories may enter regions that are far from previously discovered configurations.

For a sampled configuration \(x\), define a novelty score

\[
N(x),
\]

which may be based on distance in representation space, density estimation, or representation-model uncertainty.

A region is a candidate for a new metastable state if:

1. its novelty score is high,
2. several independent trajectories revisit the region,
3. trajectories remain locally confined for a significant time,
4. the region is distinguishable from known metastable basins.

Once promoted, assign the new basin a label

\[
C_k.
\]

The discovered metastable states are then

\[
C_1,\ldots,C_K.
\]

Initially,

\[
C_1=A,
\qquad
C_2=B.
\]

---

# 19. Multi-basin committors

Once several metastable states have been discovered, a scalar source-to-target committor is not sufficient to describe global structure.

Let

\[
\mathcal C
=
C_1\cup\cdots\cup C_K.
\]

For a state outside \(\mathcal C\), define

\[
q_k(x)
=
\Pr_x[
\text{the first basin in }
\{C_1,\ldots,C_K\}
\text{ reached is }C_k
].
\]

The vector

\[
\mathbf q(x)
=
(q_1(x),\ldots,q_K(x))
\]

satisfies

\[
\sum_{k=1}^K q_k(x)=1.
\]

Each component can be learned using the same short-burst Bellman equation.

For a burst from \(x\):

- if it first reaches basin \(C_k\), the target vector is the \(k\)-th unit vector;
- if it reaches no known basin, the target is the value vector at the burst endpoint.

Thus,

\[
\mathbf q(x)
=
\mathbb E[\mathbf q(X_\sigma)].
\]

The multi-basin committor provides a local probabilistic map of the future metastable structure.

---

# 20. Committor entropy and branching

Define the committor entropy

\[
H(x)
=
-\sum_{k=1}^K
q_k(x)\log q_k(x).
\]

If one component dominates, then

\[
H(x)
\]

is small.

This indicates that the future metastable outcome is relatively certain.

If several components have comparable probabilities, then

\[
H(x)
\]

is large.

High entropy indicates:

- basin boundaries,
- transition regions,
- or branching regions.

A high-entropy region should often receive additional simulation budget because it may reveal multiple pathways.

---

# 21. Search policy

The algorithm maintains a set of candidate launch configurations.

For each candidate configuration \(x\) and candidate perturbation direction \(u\), define a search score.

One possible score is

\[
S(x,u)
=
\alpha P(x,u)
+
\beta U(x,u)
+
\gamma N(x,u)
+
\eta T(x)
+
\zeta G(x,u).
\]

The terms are:

### Progress term

\[
P(x,u)
\]

measures predicted increase in the source-to-target committor.

For example,

\[
P(x,u)
=
\max\{0,\nabla q(x)^Tu\}.
\]

### Uncertainty term

\[
U(x,u)
\]

measures uncertainty in the committor or local transition model.

### Novelty term

\[
N(x,u)
\]

rewards directions leading away from well-sampled regions.

### Transition importance term

For a scalar committor, define

\[
T(x)
=
4q(x)(1-q(x)).
\]

This is maximal near

\[
q(x)=\frac12.
\]

### Geometry term

\[
G(x,u)
\]

may reward directions associated with finite-time expansion or previously observed escape.

The coefficients

\[
\alpha,\beta,\gamma,\eta,\zeta
\]

control the exploration/exploitation balance.

---

# 22. Preserve multiple pathways

A greedy policy that always maximizes the committor gradient may collapse onto a single pathway.

Therefore, candidate directions should include:

1. random directions,
2. the committor-gradient direction,
3. dominant locally expanding directions,
4. directions leading to uncertain regions,
5. directions chosen to maximize diversity.

A practical scheduler should select a diverse batch rather than a single best candidate.

For example, after computing scores, choose a subset maximizing both total score and mutual separation in representation space.

This preserves competing pathways.

---

# 23. Isocommittor-level exploration

The scalar committor provides a natural way to organize the source-to-target search.

Choose levels

\[
0=\alpha_0
<
\alpha_1
<
\cdots
<
\alpha_L=1.
\]

For example,

\[
\alpha_\ell=\frac{\ell}{L}.
\]

Configurations near

\[
q(x)\approx\alpha_\ell
\]

form an approximate progress layer.

The search can proceed by:

1. maintaining representative configurations at each level,
2. launching short bursts from those representatives,
3. identifying endpoints that reach higher committor levels,
4. clustering these endpoints into distinct branches,
5. preserving representatives from each branch.

This creates a tree or network of transition tubes rather than a single path.

The procedure is especially useful for avoiding premature commitment to one reaction channel.

---

# 24. Extracting candidate pathways

After sufficient exploration, construct a graph of representative configurations.

Each representative configuration is a vertex.

A directed edge

\[
x_i\rightarrow x_j
\]

is added when short simulations from \(x_i\) repeatedly reach the neighborhood represented by \(x_j\).

Each edge stores:

- estimated transition probability,
- uncertainty,
- mean physical transition time,
- change in committor,
- and local geometric information.

Candidate pathways are then sequences

\[
x_{i_0}
\rightarrow
x_{i_1}
\rightarrow
\cdots
\rightarrow
x_{i_m},
\]

beginning near \(A\) and ending near \(B\).

A useful constraint is that the committor should generally increase along a productive path:

\[
q(x_{i_0})
<
q(x_{i_1})
<
\cdots
<
q(x_{i_m}).
\]

The constraint need not be strictly enforced, because physical reactive trajectories can temporarily decrease in committor.

Multiple branches should be retained whenever they are dynamically distinguishable.

---

# 25. Building the metastable-state graph

The global graph contains one vertex for each discovered metastable state:

\[
C_1,\ldots,C_K.
\]

A directed edge

\[
C_i\rightarrow C_j
\]

indicates observed dynamical connectivity.

The graph should store separate information for:

- topological connectivity,
- transition probabilities,
- transition times,
- pathway representatives,
- uncertainty.

During adaptive exploration, raw counts of transitions should not automatically be interpreted as equilibrium kinetic rates, because the algorithm deliberately oversamples some regions.

Therefore, distinguish:

## Discovery graph

Used to answer:

> Which states and pathways exist?

Adaptive sampling is acceptable.

## Kinetic graph

Used to estimate:

> How often does the physical system transition between states?

This requires carefully estimated conditional transition statistics and, if necessary, additional unbiased simulations from representative basin ensembles.

---

# 26. Data stored for every short burst

Each burst should generate a record containing at least:

\[
\begin{aligned}
&\text{starting state }x,\\
&\text{starting representation }z=\phi(x),\\
&\text{physical burst length},\\
&\text{random seed or replica identifier},\\
&\text{terminal status},\\
&\text{endpoint }x',\\
&\text{endpoint representation }z'=\phi(x'),\\
&\text{first known basin hit, if any},\\
&\text{parent configuration or search branch},\\
&\text{sampling-policy metadata}.
\end{aligned}
\]

The physical transition data should be stored independently from the adaptive scheduling information.

This makes it possible to retrain models later with different value functions or basin definitions.

---

# 27. Core software interfaces

A minimal simulator interface is:

```text
State clone(State x)

State evolve_unbiased(
    State x,
    Time h,
    StopCondition stop
)

State perturb(
    State x,
    Direction u,
    Scale epsilon
)

Vector features(State x)

BasinLabel classify_basin(State x)
```

The stop condition should detect first entry into known terminal basins.

The framework should also support:

```text
List<State> run_replicas(
    State x,
    Time h,
    Integer K
)
```

for independent replicas.

The high-level system consists of five modules.

### 1. Simulator adapter

Responsible for physical simulation.

### 2. Representation and geometry module

Computes

\[
z=\phi(x),
\]

distances, local directions, and finite-time response.

### 3. Basin manager

Discovers, validates, merges, and splits metastable regions.

### 4. Value-learning module

Learns:

- scalar source-to-target committors,
- multi-basin committor vectors,
- uncertainty.

### 5. Adaptive scheduler

Chooses:

- starting configurations,
- perturbation directions,
- number of replicas,
- and simulation budget allocation.

---

# 28. Main algorithm

The complete algorithm operates in rounds.

## Initialization

Start with representative ensembles for:

\[
A
\]

and

\[
B.
\]

Generate an initial set of trajectories leaving \(A\).

Initialize a database

\[
\mathcal D
\]

of short-burst transitions.

Initialize:

- the committor model,
- the uncertainty model,
- the basin manager,
- the local geometry estimator.

---

## Adaptive round

At round \(r\):

### Step 1: update the representation

Using all accumulated data, update or refine

\[
\phi.
\]

If the representation changes significantly, previously stored states can be re-embedded.

### Step 2: update metastable states

Cluster newly discovered regions.

For each candidate region, estimate:

- return probability,
- escape probability,
- internal relaxation,
- distinctness from known basins.

Promote sufficiently stable clusters to new basins.

### Step 3: update scalar committor

Train

\[
q_{A\rightarrow B}(x)
\]

using short-burst temporal-difference or fitted value iteration.

### Step 4: update multi-basin committor

Train

\[
\mathbf q(x)
\]

using all currently known metastable states.

### Step 5: estimate uncertainty

Train an ensemble or bootstrap models to estimate:

\[
U_q(x).
\]

### Step 6: estimate local geometry

For selected high-value configurations, run paired directional perturbations and estimate:

\[
b_h(z),
\qquad
M_h(z),
\qquad
\Sigma_h(z).
\]

### Step 7: generate candidate launches

Candidates are drawn from:

- uncertain regions,
- intermediate committor levels,
- high-entropy regions,
- newly discovered frontiers,
- metastable basin boundaries,
- locally expanding directions.

### Step 8: score candidates

Compute

\[
S(x,u)
\]

for each candidate state and direction.

### Step 9: select a diverse batch

Choose configurations with high scores while preventing all simulations from concentrating on one branch.

### Step 10: run new unbiased bursts

Launch the selected simulations and append all results to

\[
\mathcal D.
\]

Then begin the next round.

---

# 29. Pseudocode

```text
initialize source basin A
initialize target basin B

basins = {A, B}
database = initial_short_bursts_from(A)

initialize scalar_committor
initialize multibasin_committor
initialize uncertainty_model
initialize basin_manager
initialize geometry_model

while not stopping_condition():

    representation.update(database)

    new_basins = basin_manager.discover(database)

    basins.add(new_basins)

    scalar_committor.fit_TD(
        database,
        source=A,
        target=B
    )

    multibasin_committor.fit_TD(
        database,
        terminal_basins=basins
    )

    uncertainty_model.fit(database)

    important_states = select_geometry_queries(
        database,
        scalar_committor,
        uncertainty_model,
        basins
    )

    for x in important_states:
        directions = generate_directions(
            random,
            committor_gradient,
            unstable_modes,
            diverse_directions
        )

        geometry_model.update(
            paired_short_bursts(x, directions)
        )

    candidates = generate_launch_candidates(
        database,
        scalar_committor,
        multibasin_committor,
        uncertainty_model,
        geometry_model
    )

    scores = score_candidates(candidates)

    launch_batch = diverse_select(
        candidates,
        scores,
        simulation_budget
    )

    results = []

    for launch in launch_batch:
        results.append(
            run_unbiased_short_bursts(launch)
        )

    database.add(results)

build_metastable_graph(database, basins)

extract_multiple_source_target_pathways(
    database,
    scalar_committor,
    multibasin_committor
)
```

---

# 30. Choosing the burst length

The burst length \(h\) is an important parameter.

If \(h\) is too short:

- thermal noise may dominate,
- local displacement may be too small,
- value propagation may be slow.

If \(h\) is too long:

- local geometry estimates become nonlocal,
- trajectories may cross multiple structures,
- the learned finite-time map becomes harder to interpret.

A useful strategy is to use several burst lengths

\[
h_1<h_2<h_3.
\]

Use shorter bursts for:

- local Jacobian estimation,
- local noise estimation.

Use intermediate bursts for:

- temporal-difference learning,
- transition connectivity.

Use longer bursts selectively for:

- metastability validation,
- pathway refinement.

Agreement of inferred structures across several values of \(h\) is an important robustness check.

---

# 31. Choosing perturbation size

The perturbation scale \(\varepsilon\) should satisfy two competing requirements.

It must be large enough that the response exceeds simulation noise.

It must be small enough that the local approximation

\[
F_h(z+\delta)
\approx
F_h(z)+M_h(z)\delta
\]

remains valid.

Therefore, geometry estimates should be repeated for several values

\[
\varepsilon_1<\varepsilon_2<\varepsilon_3.
\]

If the estimated directional response changes dramatically with \(\varepsilon\), the neighborhood is not well approximated by a linear local model.

---

# 32. Adaptive number of replicas

Not every state requires the same number of short simulations.

For a starting state \(x\), suppose burst outcomes have high variance or the value estimate is uncertain.

Then allocate more replicas.

A simple rule is:

\[
K(x)
=
K_{\min}
+
c\,
\operatorname{Uncertainty}(x),
\]

with appropriate clipping between minimum and maximum replica counts.

Transition-state candidates, high-entropy branching regions, and new metastable candidates should generally receive more replicas than well-understood basin interiors.

---

# 33. Local geometry as a secondary search signal

The local geometry should not determine the entire search policy.

Instead, it can answer questions such as:

### Is this region locally trapped?

Strong contraction suggests that new trajectories launched very nearby will provide redundant information.

### Is there an escape direction?

A dominant singular direction with

\[
s_1(M_h)>1
\]

may provide a useful candidate direction for exploration.

### Is this a one-dimensional transition bottleneck?

A region near

\[
q(x)\approx\frac12
\]

with one dominant expanding direction and contraction in most transverse directions is a strong transition-state candidate.

### Is the region highly branching?

Several significant directions, together with high multi-basin committor entropy, suggest multiple possible exits.

Thus local geometry improves the search policy but does not replace the committor.

---

# 34. Pathway refinement

Once the algorithm has discovered a transition tube, the pathway can be refined.

Choose configurations

\[
x_0,\ldots,x_L
\]

with approximately increasing committor values

\[
q(x_\ell)\approx\alpha_\ell.
\]

For each \(x_\ell\):

1. launch a local swarm of short trajectories,
2. retain endpoints that connect toward neighboring committor levels,
3. cluster the resulting endpoints,
4. preserve multiple branches,
5. replace the representative by a central or dynamically representative configuration.

This produces a collection of pathway strings or a pathway network.

A configuration near

\[
q(x)\approx\frac12
\]

can be subjected to additional committor estimation and local geometry analysis to refine the transition-state region.

---

# 35. Recommended search priorities

At any point, simulation effort can be divided among several categories.

A practical policy is:

### Exploitation

Configurations with:

- moderate committor values,
- predicted progress toward the target.

### Uncertainty reduction

Configurations with large

\[
U_q(x).
\]

### Pathway diversity

Configurations representing different transition branches.

### Metastable discovery

Novel configurations with evidence of local retention.

### Transition-state refinement

Configurations near

\[
q(x)\approx\frac12
\]

with large sensitivity or uncertain connectivity.

The exact allocation should adapt to the current state of knowledge rather than remain fixed.

---

# 36. Diagnostics

The implementation should continuously monitor the following quantities.

## Bellman consistency

For held-out bursts, compute

\[
r(x)
=
q_\theta(x)
-
Y.
\]

The residual should decrease as the model improves.

## Boundary conditions

Verify that:

\[
q(x)\approx0
\]

for independent samples from \(A\), and

\[
q(x)\approx1
\]

for independent samples from \(B\).

## Committor calibration

For selected configurations \(x\), launch longer independent trajectories until they reach \(A\) or \(B\).

Compare the empirical probability

\[
\hat p_B(x)
\]

with the learned value

\[
q_\theta(x).
\]

## Representation consistency

Check whether states with similar \(z\) have similar short-time transition distributions.

If not, the representation is too non-Markovian.

## Basin robustness

Verify that proposed metastable states persist when:

- lag time changes,
- clustering parameters change,
- new trajectories are added.

## Geometry robustness

Verify that dominant local directions are stable across:

- perturbation scales,
- burst lengths,
- replica resampling.

## Pathway reproducibility

Repeated adaptive searches should rediscover major transition branches.

---

# 37. Important failure modes

## Missing momentum or hidden variables

If \(z\) does not contain enough state information, the apparent dynamics in \(z\) may be non-Markovian.

The remedy is to include momentum, auxiliary variables, or history.

## Physically invalid perturbations

A random displacement may violate bond constraints or generate unrealistic energies.

The perturbation operator should:

- respect constraints,
- project onto valid molecular coordinates,
- or perturb in an internal-coordinate tangent space.

## Mistaking thermal noise for instability

A large endpoint variance does not imply a locally unstable direction.

Mean directional response and fluctuation covariance should be estimated separately.

## Greedy committor ascent

Always following

\[
\nabla q
\]

may miss alternative pathways.

Maintain explicit novelty and diversity.

## Premature basin creation

A cluster should not immediately be declared metastable because it is geometrically dense.

Require dynamical evidence of retention and delayed escape.

## Using adaptive transition counts as kinetic rates

The scheduler intentionally changes where trajectories start.

Therefore, raw counts can describe discovery connectivity but not automatically equilibrium kinetics.

## Self-reinforcing value-function errors

Temporal-difference learning bootstraps from its own predictions.

Use:

- held-out validation,
- target networks,
- ensembles,
- direct terminal rollouts,
- and periodic fitted-value regression.

---

# 38. Minimal viable implementation

A useful first implementation does not need every component.

## Phase 1: source-to-target committor search

Implement:

- full-state simulator adapter,
- representation \(\phi\),
- source \(A\),
- target \(B\),
- short-burst database,
- scalar temporal-difference committor,
- uncertainty ensemble,
- novelty score.

Use the scheduler to discover regions with:

\[
0<q(x)<1.
\]

## Phase 2: pathway branching

Add:

- isocommittor levels,
- clustering of candidate transition endpoints,
- diversity-preserving selection.

This should reveal multiple source-to-target pathways.

## Phase 3: metastable discovery

Add:

- candidate cluster detection,
- retention testing,
- escape testing,
- promotion of new metastable states.

## Phase 4: multi-basin value learning

Replace the purely scalar picture with

\[
\mathbf q(x)
=
(q_1(x),\ldots,q_K(x)).
\]

Use committor entropy to identify boundaries and branching regions.

## Phase 5: local geometry

Add paired directional bursts and estimate:

\[
b_h(z),
\qquad
M_h(z),
\qquad
\Sigma_h(z).
\]

Use this information to improve direction selection and transition-state classification.

---

# 39. Final conceptual model

The complete algorithm learns four complementary objects.

## 1. A value function

\[
q_{A\rightarrow B}(x)
=
\Pr_x[\tau_B<\tau_A].
\]

This answers:

> How much progress has been made from source to target?

## 2. A multi-basin value vector

\[
\mathbf q(x)
=
(q_1(x),\ldots,q_K(x)).
\]

This answers:

> Which metastable states are dynamically reachable next?

## 3. A local dynamical model

\[
b_h(z),\qquad M_h(z),\qquad \Sigma_h(z).
\]

This answers:

> How do nearby perturbations move, grow, contract, and fluctuate?

## 4. A metastable transition graph

\[
G=(V,E),
\]

where vertices \(V\) are discovered metastable states and edges \(E\) represent observed dynamical connectivity.

This answers:

> What is the global organization of the conformational landscape?

These objects reinforce one another.

The committor guides the search toward the target.

Uncertainty prevents the algorithm from trusting unsupported predictions.

Novelty discovers new regions.

Multi-basin committors reveal branching structure.

Metastability testing converts repeatedly visited regions into nodes of the global map.

Local geometry identifies useful escape directions and transition-state structure.

The resulting system is therefore not simply a classifier of individual points. It is an **adaptive, value-learning exploration algorithm for constructing a dynamical map of the protein while simultaneously discovering source-to-target transition pathways**.

The key computational advantage is that the simulator never needs to solve the rare-event problem in one shot. Long-range information is propagated backward through the state space by the Bellman relation

\[
q(x)
=
\mathbb E[q(X_\sigma)\mid X_0=x],
\]

so a large collection of short molecular-dynamics bursts can collectively learn a long-time transition probability.

This provides the central loop:

\[
\boxed{
\text{short unbiased bursts}
\rightarrow
\text{learn transition/value model}
\rightarrow
\text{estimate uncertainty and local geometry}
\rightarrow
\text{select informative new launch points}
\rightarrow
\text{discover pathways and basins}
\rightarrow
\text{repeat}
}
\]

The resulting architecture is suitable for implementation directly on top of an existing simulation framework.
# 40. Tabular variant: committor values on a discretization

The preceding sections learn a parameterized approximation \(q_\theta\). A simpler
variant stores committor values directly on a discretization of the search
representation. This is not merely a degraded fallback: with indicator functions
as the basis it is the original Galerkin form of the short-burst estimator
(DGA; Thiede *et al.* 2019), it coincides with the Markov-state-model committor,
and it eliminates two of the failure modes listed in Section 37.

## 40.1 The scheme

Partition the representation space into cells

\[
S_1,\dots,S_n,
\]

for example by \(k\)-means microstates (practical in 10–50 dimensional TICA-like
spaces) or by a grid or Voronoi partition in low dimension.

Each stored burst contributes one transition count: from the cell containing its
starting representation to the cell containing its representation at the stopped
time \(\sigma=\min(h,\tau_{AB})\). Entry into \(A\) or \(B\) *during* the burst
must be detected as in Section 6, and such bursts are absorbed at the boundary
rather than counted at their endpoint.

Let \(\widehat P_{ij}\) be the row-normalized count matrix. The committor values
\(q_i\) on the cells solve the linear system

\[
q_i=\sum_j \widehat P_{ij}\,q_j \quad\text{for interior cells},
\]

with

\[
q_i=0 \ \text{ for } S_i\subset A,
\qquad
q_i=1 \ \text{ for } S_i\subset B.
\]

This is a sparse direct solve — milliseconds for \(10^3\)–\(10^4\) cells. The
fitted-value iteration of Section 7, the temporal-difference scheme of Section 8,
and the multi-step targets of Section 10 all collapse into this single solve: no
learning rate, no target network \(\bar\theta\), no bootstrapping instability.

## 40.2 Uncertainty and search policy

Sampling each count row from its Dirichlet posterior and re-solving gives a
posterior ensemble of committor vectors, hence a per-cell variance
\(U_q(S_i)\) — replacing the model ensemble of Section 11 at negligible cost.

The search score of Section 21 reduces to a per-cell form,

\[
S_i=\eta\,4q_i(1-q_i)+\beta\,U_q(S_i)+\gamma\,N(S_i),
\]

with \(N(S_i)\) a count-based novelty term (e.g. \(1/\text{visits}_i\)). The
directional argument \(u\) is dropped; direction selection, if used at all,
remains a separate concern (Sections 12–15).

## 40.3 Why the tabular form is stronger, not weaker

**Adaptive launching is *exactly* harmless.** Section 9 argues that adaptive
launching does not bias the committor. With function approximation this argument
is incomplete: the regression minimizes a sampling-measure-weighted projection
of the Bellman error, so the *fixed point itself* depends on where samples are
collected. Tabularly, each row \(\widehat P_{ij}\) is estimated conditionally on
starting in \(S_i\); adaptive launching changes only the per-row sample counts,
never a row's expectation. The claim of Section 9 holds rigorously.

**No self-reinforcing value errors.** The failure mode of Section 37
("self-reinforcing value-function errors") arises from bootstrapping through a
changing parameterization. The tabular fixed point is computed directly, not
iterated toward.

**Multi-basin committors are trivial.** The vector committor of Section 19 is the
same linear system solved once per basin with absorption at all of
\(C_1,\dots,C_K\); the components sum to one automatically. Promoting a new basin
mid-run (Section 18) requires only a re-solve — there is no network head to
re-initialize and no stored bootstrap targets to invalidate.

**Diagnostics become exact.** The Bellman residual of Section 36 is computable
per cell, and the boundary conditions hold by construction.

## 40.4 Costs and remedies

- **Discretization bias.** \(q\) is constant within a cell, and the error
  concentrates where \(\|\nabla q\|\) is large — precisely the transition
  region. Remedy: adaptively refine cells with \(q_i\in[0.2,0.8]\), i.e. use
  the committor itself as the refinement coordinate.
- **Non-Markovianity across cells.** Cell-to-cell hop probabilities at lag
  \(h\) inherit memory the cells cannot resolve. Remedies, in escalating
  order: a longer lag for the count matrix; history-augmented cells (the haMSM
  construction of Copperman & Zuckerman 2020); finally the parameterized
  \(q_\theta\) of Sections 7–8.
- **No generalization.** An unseen configuration receives the value of its
  nearest cell. For scheduling this suffices (launches always start from
  visited frames). For evaluating \(q\) at arbitrary configurations, train the
  parameterized model *afterwards* on the converged cell values
  \(\{(z_i,q_i)\}\) — a supervised regression, far better conditioned than
  temporal-difference learning from scratch.
- **Scale.** Comfortable to \(\sim 10^4\) cells. A genuinely high-dimensional
  representation with no adequate low-dimensional reduction is where the
  tabular form fails and the network of Section 7 earns its complexity.

## 40.5 Recommended position in the build order

The tabular variant should precede Phase 1 of Section 38 (call it Phase 0). It
exercises the entire loop — burst database, boundary detection, committor
estimate, uncertainty, scheduler, refinement — with no learning machinery, so
every failure observed is a failure of the loop, not of the optimizer. Its
output supplies both the baseline the neural version must beat and the
supervised targets that make training the neural version easy.
