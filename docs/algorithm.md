# How TMDP works

TMDP receives a table with one row per sample and one column per attribute. It returns a client
for every row. The user sets three things: how skewed each attribute should be across clients,
how unequal the client sizes should be, and the seed.

| Symbol | Meaning | In the code |
|---|---|---|
| $K$ | number of clients | `n_clients` |
| $a = (a_1, \dots, a_D)$ | joint cell, one level per dimension | row of `result.codes` |
| $\hat P(a)$ | share of all samples in cell $a$ | `result.global_joint` |
| $w_k$ | intended share of samples for client $k$ | `result.client_shares` |
| $\alpha_d$ | concentration of dimension $d$, smaller is more skewed | `DimensionSpec.alpha` |
| $\gamma_d$ | tilt strength of dimension $d$, from 0 to 1 | `DimensionSpec.gamma` |
| $G^0, G^*, \hat G$ | requested, projected and realised allocation | `requested_joint`, `projected_joint`, `realised_joint` |

All code for the five stages is in [`src/tmdp/partitioner.py`](../src/tmdp/partitioner.py), in the
order below.

## Stage 0. Joint cells

Every attribute is mapped to discrete levels. A cell is one combination of levels, and
$\hat P(a)$ is its share of the data. Only populated cells are used later, so TMDP never asks for a
combination that does not exist in the data.

## Stage 1. Client shares and preferences

$$w \sim \mathrm{Dir}(\alpha_q \mathbf 1_K), \qquad
\theta_d(\cdot, v) \sim \mathrm{Dir}(\alpha_d K w)$$

$\theta_d(k, v)$ is the share of level $v$ that client $k$ would like to hold. Its mean is $w_k$, so
without further information each client expects its fair share of every level. With
`quantity_alpha=numpy.inf` the client shares are equal.

## Stage 2. Tilted request

$$G^0(k, a) \propto w_k \hat P(a) \prod_{d=1}^{D}
\left[\frac{\theta_d(k, a_d)}{w_k}\right]^{\gamma_d}$$

The starting point $w_k \hat P(a)$ gives every client the pooled distribution. Each dimension then
tilts it. With $\gamma_d = 0$ the factor is 1 and the dimension is left alone. With $\gamma_d = 1$ the
sampled preference applies in full. The tilts act on single dimensions, so the request adds no new
interaction between them.

## Stage 3. Projection onto feasible allocations

The request usually needs more samples of some cells than exist, and it does not give the clients
exactly the sizes $w$. The feasible allocations are

$$\mathcal U(w, \hat P) = \Big\{ G \ge 0 : \sum_a G(k, a) = w_k, \;\; \sum_k G(k, a) = \hat P(a) \Big\}$$

and TMDP takes the one closest to the request:

$$G^* = \arg\min_{G \in \mathcal U(w, \hat P)} \mathrm{KL}(G \,\|\, G^0)$$

This is solved by Sinkhorn scaling, which rescales rows and columns in turn. The scaling keeps the
odds ratios of $G^0$, so the correction changes margins and not the interaction structure.

## Stage 4. Assignment

- **Row by row** (default). The samples of each cell are split among clients by one multinomial draw
  with probabilities $G^*(k, a) / \hat P(a)$. Client sizes therefore vary a little around $w$.
- **Whole units** (`unit_column`). Units are assigned from the largest to the smallest. Each goes
  to the client where it meets the most unmet demand and causes the least excess.

## Reading the control report

A request is a wish, not a guarantee. `control_report(result)` shows the mean pairwise
Jensen-Shannon divergence of every dimension after Stages 2, 3 and 4.

| Column | Question it answers |
|---|---|
| `requested` | How much skew did the parameters and the seed ask for? |
| `projected` | How much of it is feasible with these data? |
| `realised` | How much did the final partition get? |
| `projection_change` | What did feasibility cost? |
| `realisation_change` | What did the discrete assignment add or remove? |
| `control_error` | Sum of the two changes |

A large negative `projection_change` means that the data cannot support the request. This happens
when the attributes depend strongly on each other, when $\alpha$ is very small, or when a level is
rare. A large `realisation_change` means that there are too few samples or units for the number of
clients. Report the realised values together with $\alpha$ and $\gamma$ in any experiment.

A dimension with $\gamma = 0$ can still become skewed when it depends on a tilted one. Set it as a
dimension with `gamma=0.0` anyway, so that it takes part in the projection and in the report.
