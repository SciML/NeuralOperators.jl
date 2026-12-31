# Public API

The exported API consists of ready-to-use operator-learning models, reusable Lux layers,
and the transforms used by spectral layers.


## Pre-Built Architectures

```@docs
NOMAD
DeepONet
FourierNeuralOperator
FactorizedFourierNeuralOperator
AdaptiveFourierNeuralOperator
NORM
GNOT
```


## Building blocks

```@docs
OperatorConv
SpectralConv
OperatorKernel
SpectralKernel
GridEmbedding
ComplexDecomposedLayer
SoftGating
```

## Transforms

```@docs
NeuralOperators.FourierTransform
NeuralOperators.LaplaceBeltramiTransform
NeuralOperators.laplace_beltrami_basis
```

## Developer Extension API

!!! warning
    This interface is for package developers implementing transforms for
    [`OperatorConv`](@ref). Application code should use [`FourierTransform`](@ref),
    [`SpectralConv`](@ref), or [`SpectralKernel`](@ref) instead. The developer interface is
    versioned, but it is not exported and must be imported or qualified explicitly.

```@docs
NeuralOperators.AbstractTransform
NeuralOperators.transform
NeuralOperators.truncate_modes
NeuralOperators.inverse
```
