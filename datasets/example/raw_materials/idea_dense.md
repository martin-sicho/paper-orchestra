# Problem Statement

The minimum inhibitory concentration (MIC) is the lowest concentration of a
compound that prevents visible growth of a bacterial strain under standardised
conditions. For *Staphylococcus aureus* it is determined by broth microdilution:
the compound is presented as a geometric series of concentrations, each twice the
last, and the plate is read after overnight incubation. The readout is therefore
not a continuous measurement but a position in a discrete ladder of
concentrations $\{c_{\min}, 2c_{\min}, 4c_{\min}, \dots, c_{\max}\}$. A
determination takes roughly 20 hours per plate and several independent replicates
are needed before a value is trustworthy, which puts exhaustive screening of a
virtual library beyond reach.

Existing computational predictors suffer from two defects.

**Thresholded classification.** Most published models reduce the task to binary
classification against a fixed cut-off, typically active if $\mathrm{MIC} \le 32$
µg/mL. This discards the ordering within each class, which is precisely the
information needed to rank a virtual library, and it makes the model's output
dependent on a threshold that varies between laboratories and publications.

**Fixed molecular descriptors.** Models that do regress a numeric potency are
usually built on a precomputed descriptor vector $\mathbf{d} \in \mathbb{R}^{p}$,
assembled from physicochemical properties and substructure fingerprints. The
descriptor set is chosen before the model sees any data, so any structural motif
that governs potency but is not expressible in the chosen basis cannot be
represented at all, however much data is available.

A third defect is independent of the model class and, we argue, more damaging.

**Censoring and interval structure.** A reported MIC of $8$ µg/mL means the
compound inhibited growth at $8$ µg/mL and failed to inhibit it at $4$ µg/mL. The
underlying quantity therefore lies in the half-open interval $(4, 8]$ µg/mL and
is not the point $8$. At the ends of the ladder the observation is censored
outright: a compound recorded as $> c_{\max}$ was never observed to be inactive,
only never observed to be active at any tested concentration, and its true MIC
lies in $(c_{\max}, \infty)$. Training a regressor on the reported number with a
squared-error loss asserts a precision the assay does not have, and at the
censored end it asserts a value the assay never produced.

# Core Hypothesis

Let $\mathcal{M}$ be a molecule and $y$ its true $\log_2$ MIC against *S.
aureus*. We hypothesise that:

1. A representation $\mathbf{h}_{\mathcal{M}}$ learned end-to-end from the
   molecular graph yields more accurate potency predictions than a fixed
   descriptor vector $\mathbf{d}_{\mathcal{M}}$, because the learned
   representation is optimised for this target rather than chosen in advance.
2. A loss that scores a prediction by whether it falls inside the interval the
   assay resolved, rather than by its distance from the reported point, yields
   better predictions than squared error on the reported value, because it
   encodes the actual information content of a doubling dilution readout and
   handles censored observations without discarding them.
3. The two contributions are separable: each improves performance alone, and
   their combination improves it further.

# Proposed Methodology

## Molecular representation

A compound is represented as an undirected graph $G = (V, E)$ in which $V$ is the
set of heavy atoms and $E$ the set of covalent bonds. Hydrogens are implicit.
Each atom $v \in V$ carries an initial feature vector $\mathbf{x}_v \in
\mathbb{R}^{d_0}$ formed by concatenating one-hot encodings of element, formal
charge, degree, hybridisation, ring membership and aromaticity. Each bond
$(u,v) \in E$ carries $\mathbf{e}_{uv} \in \mathbb{R}^{d_e}$ encoding bond order,
conjugation, ring membership and stereochemistry.

## Message passing

The encoder is a message-passing graph neural network of $T$ layers. Write
$\mathbf{h}_v^{(t)} \in \mathbb{R}^{d}$ for the hidden state of atom $v$ after
layer $t$, and $\mathcal{N}(v)$ for the atoms bonded to $v$. The initial state is
a linear embedding of the atom features,

$$
\mathbf{h}_v^{(0)} = \mathbf{W}_0\,\mathbf{x}_v + \mathbf{b}_0 ,
\qquad \mathbf{W}_0 \in \mathbb{R}^{d \times d_0},\ \mathbf{b}_0 \in \mathbb{R}^{d} .
$$

At each layer every atom collects a message from its bonded neighbours,

$$
\mathbf{m}_v^{(t+1)} = \sum_{u \in \mathcal{N}(v)}
   \phi\!\left( \mathbf{h}_u^{(t)},\, \mathbf{h}_v^{(t)},\, \mathbf{e}_{uv} \right),
$$

where $\phi : \mathbb{R}^{d} \times \mathbb{R}^{d} \times \mathbb{R}^{d_e} \to
\mathbb{R}^{d}$ is a learned message function shared across all layers' edges,
implemented as a two-layer perceptron applied to the concatenation
$[\mathbf{h}_u^{(t)} \,\Vert\, \mathbf{h}_v^{(t)} \,\Vert\, \mathbf{e}_{uv}]$.
The sum over neighbours makes the message invariant to the order in which bonds
are enumerated.

The state is then updated with a gated residual update,

$$
\mathbf{h}_v^{(t+1)} = \mathrm{LayerNorm}\!\left(
   \mathbf{h}_v^{(t)} + \sigma\!\left( \mathbf{W}_g \mathbf{m}_v^{(t+1)} \right)
   \odot \psi\!\left( \mathbf{m}_v^{(t+1)} \right)
\right),
$$

in which $\psi$ is a two-layer perceptron, $\sigma$ the logistic sigmoid,
$\mathbf{W}_g \in \mathbb{R}^{d \times d}$ a learned gate projection and $\odot$
the elementwise product. The residual term lets information from early layers
survive to the end, and the gate lets an atom ignore an uninformative
neighbourhood. After $T$ layers, $\mathbf{h}_v^{(T)}$ summarises the chemical
environment of $v$ within $T$ bonds.

## Pooling and prediction head

Atom states are pooled into a single molecular vector by attention-weighted
summation,

$$
\alpha_v = \frac{\exp\!\left( \mathbf{a}^{\top} \mathbf{h}_v^{(T)} \right)}
                {\sum_{w \in V} \exp\!\left( \mathbf{a}^{\top} \mathbf{h}_w^{(T)} \right)},
\qquad
\mathbf{h}_{G} = \sum_{v \in V} \alpha_v\, \mathbf{h}_v^{(T)} ,
$$

where $\mathbf{a} \in \mathbb{R}^{d}$ is a learned attention vector and
$\alpha_v$ the weight of atom $v$, with $\sum_v \alpha_v = 1$. Attention pooling
is used rather than a plain mean so that a potency-determining substructure is
not diluted by the rest of a large molecule.

A prediction head maps the molecular vector to a scalar potency,

$$
\hat{y} = \mathbf{w}^{\top} \rho\!\left( \mathbf{h}_{G} \right) + b ,
$$

with $\rho$ a two-layer perceptron, $\mathbf{w} \in \mathbb{R}^{d_h}$ and $b \in
\mathbb{R}$. The quantity $\hat{y}$ is a prediction of $\log_2(\mathrm{MIC} /
1\,\mu\mathrm{g\,mL^{-1}})$, so that one unit of $\hat{y}$ is exactly one step of
the dilution ladder and an error of one unit means the same thing for a potent
compound as for a weak one.

## Interval-censored training objective

For compound $i$ the assay resolves an interval $(l_i, u_i]$ on the $\log_2$
scale: if the reported MIC is $m_i$ µg/mL and the dilution factor is two, then
$u_i = \log_2 m_i$ and $l_i = u_i - 1$. For a right-censored observation reported
as $> c_{\max}$, we set $l_i = \log_2 c_{\max}$ and $u_i = +\infty$. For a
left-censored observation reported as $\le c_{\min}$, we set $l_i = -\infty$ and
$u_i = \log_2 c_{\min}$.

A prediction anywhere inside the interval should cost nothing, and a prediction
outside it should be penalised by how far outside it falls. We therefore use the
hinge-form interval loss

$$
\mathcal{L}_i(\hat{y}_i) =
   \max\!\left( 0,\ l_i - \hat{y}_i \right)^2 +
   \max\!\left( 0,\ \hat{y}_i - u_i \right)^2 ,
$$

with the convention that a term involving an infinite bound is zero. Each term is
zero when the prediction satisfies the corresponding bound, and grows
quadratically once it does not, so the loss is continuous, differentiable almost
everywhere, and reduces to squared error in the limit $l_i \to u_i$. For a
right-censored compound only the first term can be active, which penalises the
model for claiming potency the assay never demonstrated while leaving it free to
predict any value above the tested range.

The training objective over a batch $\mathcal{B}$ is the mean loss with weight
decay,

$$
\mathcal{L} = \frac{1}{|\mathcal{B}|} \sum_{i \in \mathcal{B}} \mathcal{L}_i(\hat{y}_i)
   + \lambda \lVert \theta \rVert_2^2 ,
$$

where $\theta$ collects all learnable parameters and $\lambda$ is the weight decay
coefficient.

## Evaluation protocol

Because congeneric compounds are near-duplicates of one another, a random split
leaks information between training and test sets and inflates every metric. The
data will be partitioned by Bemis–Murcko scaffold, so that no scaffold appears on
both sides of the split and the reported numbers describe generalisation to new
chemistry.

Performance will be reported as the Spearman rank correlation $\rho_s$ between
predicted and measured potency, which measures the ordering a chemist would act
on; the mean absolute error in $\log_2$ units, which is an error expressed in
dilution steps; and the fraction of predictions falling within one dilution step
of the measured value. Censored compounds are excluded from the error metrics,
since no point value exists to compare against, but are retained in training.

## Ablations

The hypotheses are separable and will be tested separately: the same graph
architecture trained with ordinary squared error on the reported point value
isolates the contribution of the interval loss, and a descriptor baseline trained
with and without the interval loss establishes that the loss helps independently
of the representation.

# Expected Contribution

* A potency regressor for *S. aureus* that predicts a position on the dilution
  ladder rather than an activity class, built on a representation learned from
  the molecular graph.
* An interval-censored training objective that encodes the information content of
  a doubling dilution assay, including the censored observations at both ends of
  the tested range, which are conventionally discarded.
* An ablation separating the contribution of the learned representation from that
  of the loss, under a scaffold split that reports performance on chemistry
  dissimilar to the training set.
