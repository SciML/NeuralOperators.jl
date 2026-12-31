# General Neural Operator Transformers (GNOTs)

GNOT is a transformer for operator learning on irregular meshes. It evaluates the output
function at a set of query points and conditions it on any number of input functions, each
sampled on its own set of points. Neither the query points nor the input functions need to
lie on a grid, and their numbers of points are independent of each other.

The query points are embedded by a multilayer perceptron into $x_t$, and the samples of
the $i$-th input function into $y^{(i)}_s$. Each block then applies a cross-attention over
the input functions followed by a self-attention over the query points.

## Normalized linear attention

With queries $q_t = \operatorname{softmax}(W_q x_t)$, keys
$k_s = \operatorname{softmax}(W_k y_s)$, and values $v_s = W_v y_s$, the attention is

```math
z_t = q_t + \sum_{s} \frac{q_t \cdot k_s}{\sum_{s'} q_t \cdot k_{s'}} \, v_s
```

The weights are nonnegative and sum to one over $s$. Because they factor into $q_t$ and
$k_s$, the sums over $s$ are computed once and shared by all queries, so the cost is linear
in the number of points rather than quadratic. With several heads, the channels are split
into groups that attend independently, and the softmax is taken within each group.

The cross-attention adds one such sum for every input function, each with its own key and
value projections:

```math
z_t = q_t + \sum_{i} \sum_{s} \frac{q_t \cdot k^{(i)}_s}{\sum_{s'} q_t \cdot k^{(i)}_{s'}}
\, v^{(i)}_s
```

## Geometric gating

After each attention, a mixture of $E$ expert multilayer perceptrons is applied. A gating
network $G$ that sees only the coordinates $p_t$ of the query point weights the experts,

```math
x_t \leftarrow x_t + \operatorname{LayerNorm}\left(\sum_{e=1}^{E} g_e(p_t) \, M_e(x_t)\right),
\qquad g(p_t) = \operatorname{softmax}(G(p_t))
```

which lets different regions of the domain use different experts.

## Usage

Query points and input functions have the shape `(points, channels, batch)`. An input
function is usually given as its coordinates concatenated with its values. Global
parameters of a sample can be appended to the query points as extra channels after the
coordinates; `space_dim` then tells the gating networks how many leading channels are
coordinates. Alternatively, as in the paper, a parameter vector of length $p$ can be passed
as an input function with a single point, of shape `(1, p, batch)`.

```@example gnot
using NeuralOperators, Lux, Random

rng = Xoshiro(0)

# 2D query points with one global parameter, and two input functions
gnot = GNOT(
    3, (3, 2), 1;
    space_dim = 2,
    hidden_channels = 32,
    num_layers = 2,
    num_heads = 4,
    num_experts = 3,
)

ps, st = Lux.setup(rng, gnot)

x = rand(rng, Float32, 200, 3, 8)   # 200 query points: (x, y, θ)
f1 = rand(rng, Float32, 150, 3, 8)  # 150 samples of (x, y, f₁(x, y))
f2 = rand(rng, Float32, 40, 2, 8)   # 40 samples of (s, f₂(s))

u, st = gnot((x, (f1, f2)), ps, st)

size(u)
```

The same parameters can be evaluated on other discretizations:

```@example gnot
x_fine = rand(rng, Float32, 500, 3, 8)

size(first(gnot((x_fine, (f1, f2)), ps, st)))
```

!!! note "Scope"

    - **At least one input function.** If the operator depends only on the geometry, pass
      the query points themselves as the input function.
    - **No padding masks.** All samples of a batch share their numbers of points, and
      every point takes part in the attention. Meshes of different sizes need separate
      batches.
    - **Activation.** The default `gelu` is the `tanh` form used throughout this package.
      The reference implementation uses the exact form, available as `NNlib.gelu_erf`.

See [`GNOT`](@ref) for the complete constructor documentation.

## Differences from the paper

This layer follows the reference implementation released with the paper, which departs
from the equations of the paper in the following places. The formulas above describe the
implementation.

- **Aggregation over input functions.** The paper averages the cross-attention terms of
  the $L$ input functions, with a factor $1/L$ in front of the sum over $i$ (Eq. 7). The
  implementation sums them.
- **Skip term of the self-attention.** The self-attention of the paper (Eq. 9) has no
  $q_t$ term. The implementation adds $q_t$ in the self-attention as it does in the
  cross-attention.
- **Layer normalization.** The paper adds the expert mixture to $x_t$ directly (Eq. 11).
  The implementation normalizes the mixture first, and it also normalizes the query
  embeddings and the embeddings of every input function before each attention.
- **Output projection.** The implementation applies a linear layer to the output of each
  attention.

## References

- Hao et al., *GNOT: A General Neural Operator Transformer for Operator Learning*.
  ICML 2023. [arXiv:2302.14376](https://arxiv.org/abs/2302.14376).
