
# Factorized Fourier Neural Operator (F-FNO)

The Factorized Fourier Neural Operator (F-FNO) learns mappings
between discretized functions using separable Fourier representations.

Unlike a conventional Fourier Neural Operator, which performs a
joint multidimensional Fourier convolution, F-FNO applies
one-dimensional spectral convolutions independently along each
spatial axis and sums their outputs.

The model supports one, two or three spatial dimensions.

Each axis can retain at most floor(N/2) + 1 Fourier modes for an input axis of length N.

Each operator block consists of:

- Independent axis-wise spectral convolutions.
- A two-layer pointwise feedforward network.
- A residual connection applied after the nonlinear transformation.

## Usage

```julia
using NeuralOperators, Lux, Random

rng = Xoshiro(42)

model = FactorizedFourierNeuralOperator(
    (3, 3), 2, 1, 8;
    num_layers = 2
)

ps, st = Lux.setup(rng, model)

x = rand(rng, Float32, 8, 8, 2, 4)

y, st = model(x, ps, st)

size(y)
# (8, 8, 1, 4)
```

The input layout is `(spatial dimensions..., channels, batch)`.

## References

Tran, A., Mathews, A., Xie, L., and Ong, C. S. (2023).
[Factorized Fourier Neural Operators](https://arxiv.org/abs/2111.13802).
International Conference on Learning Representations (ICLR).
