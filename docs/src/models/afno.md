# Adaptive Fourier Neural Operators (AFNOs)

Adaptive Fourier Neural Operators (AFNOs) perform global token mixing using
block-diagonal complex-valued transformations in the Fourier domain.

Unlike conventional Fourier Neural Operators, AFNO shares spectral mixing
parameters across Fourier modes and uses soft-thresholding to promote
spectral sparsity.

## Spectral mixing

Given an input $x$, let $L = \prod_{i=1}^{d} N_i$ denote the total
number of spatial grid points, where $N_i$ is the size of the
$i$-th spatial dimension.

Its normalized Fourier representation is

```math
z = \frac{\mathcal{F}(x)}{\sqrt{L}}
```

The hidden channels are partitioned into $B$ independent blocks.
Each block is transformed using a two-layer complex-valued MLP:

```math
h_b = \sigma(W_{1,b}z_b + b_{1,b})
```

```math
q_b = W_{2,b}h_b + b_{2,b}
```

where the activation $\sigma$ is applied separately to the real and
imaginary components.

Soft-thresholding is then used to promote sparsity:

```math
S_\lambda(t) = \operatorname{sign}(t)\max(|t|-\lambda,0)
```

The thresholding operation is applied separately to the real and
imaginary components of the transformed, normalized Fourier
coefficients. Accordingly, the sparsity threshold $\lambda$ operates
on the normalized spectral coefficients.

The spectral mixing layer returns

```math
y = x + \sqrt{L}\mathcal{F}^{-1}(S_\lambda(q))
```

Here, $\mathcal{F}$ denotes the real-valued input Fourier transform
(`rfft`) and $\mathcal{F}^{-1}$ denotes its corresponding inverse
(`irfft`). Both transforms operate over the spatial dimensions.

## Parameter complexity

Let $C$ denote the number of hidden channels, $B$ the number of blocks,
and $r$ the spectral MLP expansion factor.

The spectral mixing layer contains

```math
P = \frac{4rC^2}{B} + 2C(r+1)
```

real-valued trainable parameters, including weights and biases.

The block-diagonal structure reduces spectral channel-mixing complexity
while keeping the number of parameters independent of spatial resolution.

## Backend compatibility

Native CPU forward execution supports higher-dimensional spatial
inputs, including four and five spatial dimensions.

Reactant execution is currently limited to three spatial dimensions
because of the underlying FFT transform rank restriction.

Setting `sparsity_threshold=0` disables spectral sparsification.

For Float16 inputs, the spectral mixer temporarily promotes its
inputs and parameters to Float32 for Fourier transforms and spectral
mixing. The output is converted back to Float16.

## Usage

```@example afno
using NeuralOperators, Lux, Random

rng = Xoshiro(42)

afno = AdaptiveFourierNeuralOperator(
    2, 1, 8;
    num_layers=2,
    num_blocks=4,
    expansion=2,
    mlp_ratio=4,
    sparsity_threshold=0.01f0,
)

ps, st = Lux.setup(rng, afno)

x = rand(rng, Float32, 16, 16, 2, 3)

y, st = afno(x, ps, st)

size(y)
```

The input layout is `(spatial_dims..., in_channels, batch_size)`.
The output preserves the spatial dimensions and replaces the input
channel dimension with `out_channels`.

The same initialized model can process different spatial resolutions
without reinitializing its parameters.

See [`AdaptiveFourierNeuralOperator`](@ref) for the complete constructor
documentation.

## References

- Guibas et al., *Adaptive Fourier Neural Operators: Efficient Token
  Mixers for Transformers*.
  [arXiv:2111.13587](https://arxiv.org/abs/2111.13587).