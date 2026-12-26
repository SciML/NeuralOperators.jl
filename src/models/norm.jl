"""
    NORM(
        tform::LaplaceBeltramiTransform,
        σ = gelu;
        chs::Dims = (1, 32, 32, 32, 32, 32, 128, 1),
        kwargs...,
    ) -> NORM

Construct a Neural Operator on Riemannian Manifolds [1] from an explicit sequence of
channel widths. The model learns mappings between functions sampled at the nodes of a mesh
or point cloud, so the geometry may be any surface or solid rather than a regular grid.

The model lifts inputs with a pointwise convolution, applies operator kernels that act on
the Laplace–Beltrami coefficients of `tform`, and projects their output with two pointwise
convolutions. As in the reference implementation, the last operator kernel has no
activation.

Inputs and outputs are shaped as `(nodes, channels, batches)`. Node coordinates are not
appended automatically; concatenate them to the input channels if the operator depends on
position.

# Arguments

- `tform::LaplaceBeltramiTransform`: Transform holding the basis of the geometry. The
  number of retained modes is the number of basis functions.
- `σ = gelu`: Activation function used by the operator kernels and penultimate projection
  layer.

# Keywords

- `chs::Dims`: Channel widths. The first and last entries are input and output widths; the
  intermediate entries configure lifting, operator, and projection layers. At least five
  entries are required.
- `kwargs...`: Additional keywords forwarded to every [`OperatorKernel`](@ref).

# Fields

- `model::AbstractLuxLayer`: Assembled Lux model.

# Returns

- A `NORM` Lux layer.

# References

[1] Gengxiang Chen and Xu Liu and Qinglu Meng and Lu Chen and Changqing Liu and Yingguang
Li, "Learning Neural Operators on Riemannian Manifolds", National Science Open 3,
20240001 (2024), doi: https://doi.org/10.1360/nso/20240001

# Examples

```jldoctest
julia> basis = [cospi(k * (i - 0.5f0) / 64) for i in 1:64, k in 0:7];

julia> norm = NORM(LaplaceBeltramiTransform(basis); chs=(2, 16, 16, 16, 32, 1));

julia> ps, st = Lux.setup(Xoshiro(0), norm);

julia> size(first(norm(rand(Float32, 64, 2, 5), ps, st)))
(64, 1, 5)
```
"""
@concrete struct NORM <: AbstractLuxWrapperLayer{:model}
    model <: AbstractLuxLayer
end

function NORM(
        tform::LaplaceBeltramiTransform,
        σ = gelu;
        chs::Dims{C} = (1, 32, 32, 32, 32, 32, 128, 1),
        kwargs...,
    ) where {C}
    @assert length(chs) ≥ 5

    modes = (size(tform.basis, 2),)
    lifting = Conv((1,), chs[1] => chs[2])
    kernels = Chain(
        [
            OperatorKernel(
                chs[i] => chs[i + 1], modes, tform, i == C - 3 ? identity : σ; kwargs...
            ) for i in 2:(C - 3)
        ]...,
    )
    projection = Chain(
        Conv((1,), chs[C - 2] => chs[C - 1], σ), Conv((1,), chs[C - 1] => chs[C])
    )

    return NORM(Chain(; lifting, kernels, projection))
end
