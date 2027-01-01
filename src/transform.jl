"""
    AbstractTransform{T}

Developer interface for transforms used by [`OperatorConv`](@ref). `T` is the coefficient
element type used to initialize the operator's transformed-space weights.

# Required Methods

An implementation must define:

- `Base.ndims(tform::MyTransform)`: Return the number of transformed spatial dimensions.
- [`transform(tform::MyTransform, x)`](@ref transform): Transform the spatial dimensions.
- [`truncate_modes(tform::MyTransform, transformed)`](@ref truncate_modes): Retain the
  modes represented by the `modes` passed to [`OperatorConv`](@ref).
- [`inverse(tform::MyTransform, transformed, x)`](@ref inverse): Return to physical space.

The final two dimensions of every array are channels and batches. `transform` and
`truncate_modes` must preserve those dimensions, and `inverse` must return an array with
the same shape as its reference input `x`. The product of the spatial dimensions returned
by `truncate_modes` must equal `prod(modes)` for the associated operator.

# Examples

```julia
module IdentityTransforms
import NeuralOperators: AbstractTransform, inverse, transform, truncate_modes

struct IdentityTransform <: AbstractTransform{Float32}
    dimensions::Int
end

Base.ndims(tform::IdentityTransform) = tform.dimensions
transform(::IdentityTransform, x::AbstractArray) = x
truncate_modes(::IdentityTransform, transformed::AbstractArray) = transformed
inverse(::IdentityTransform, transformed::AbstractArray, ::AbstractArray) = transformed
end
```
"""
abstract type AbstractTransform{T} end

Base.eltype(::Type{<:AbstractTransform{T}}) where {T} = T

"""
    transform(tform::AbstractTransform, x::AbstractArray) -> AbstractArray

Transform the spatial dimensions of `x` while preserving its final channel and batch
dimensions.

# Arguments

- `tform::AbstractTransform`: Transform implementation and its configuration.
- `x::AbstractArray`: Physical-space data shaped as `(spatial..., channels, batches)`.

# Returns

- An array whose final two dimensions equal the channel and batch dimensions of `x`.

# Extension Rules

Define `NeuralOperators.transform(::MyTransform, x::AbstractArray)` for each
[`AbstractTransform`](@ref) subtype. The returned coefficient representation must be
accepted by [`truncate_modes`](@ref) and [`inverse`](@ref).

# Examples

```julia
NeuralOperators.transform(::IdentityTransform, x::AbstractArray) = x
```
"""
function transform end

"""
    truncate_modes(tform::AbstractTransform, transformed::AbstractArray) -> AbstractArray

Select the transformed modes used by an operator layer.

# Arguments

- `tform::AbstractTransform`: Transform implementation and its mode configuration.
- `transformed::AbstractArray`: Coefficients returned by [`transform`](@ref).

# Returns

- Retained coefficients with the original channel and batch dimensions.

# Extension Rules

Define `NeuralOperators.truncate_modes(::MyTransform, transformed::AbstractArray)` for each
[`AbstractTransform`](@ref) subtype. For an [`OperatorConv`](@ref) constructed with
`modes`, the product of the retained spatial dimensions must equal `prod(modes)`.

# Examples

```julia
NeuralOperators.truncate_modes(
    ::IdentityTransform, transformed::AbstractArray
) = transformed
```
"""
function truncate_modes end

"""
    inverse(
        tform::AbstractTransform,
        transformed::AbstractArray,
        x::AbstractArray,
    ) -> AbstractArray

Map transformed data back to the physical-space shape of the reference input `x`.

# Arguments

- `tform::AbstractTransform`: Transform implementation and its configuration.
- `transformed::AbstractArray`: Full transformed array after retained modes are padded.
- `x::AbstractArray`: Reference input that defines the required output shape and value kind.

# Returns

- Physical-space data with `size(result) == size(x)`.

# Extension Rules

Define `NeuralOperators.inverse(::MyTransform, transformed::AbstractArray,
x::AbstractArray)` for each [`AbstractTransform`](@ref) subtype. The implementation must
handle the padded representation produced by [`OperatorConv`](@ref) and preserve whether
the reference input is real or complex.

# Examples

```julia
NeuralOperators.inverse(
    ::IdentityTransform, transformed::AbstractArray, ::AbstractArray
) = transformed
```
"""
function inverse end

"""
    FourierTransform{T}(modes::Dims, shift::Bool = false) -> FourierTransform

A Fourier implementation of [`AbstractTransform`](@ref).

# Type Parameters

- `T`: Complex coefficient type used for transformed-space weights, such as `ComplexF32`.

# Arguments

- `modes::Dims`: Number of retained modes along each spatial dimension.
- `shift::Bool = false`: Whether to shift non-redundant Fourier dimensions before mode
  truncation.

# Fields

- `modes::M`: Retained modes along each transformed spatial dimension.
- `shift::Bool`: Whether transformed coefficients are shifted before truncation.

# Returns

- A configured `FourierTransform{T}`.

# Examples

```jldoctest
julia> FourierTransform{ComplexF32}((8,))
FourierTransform{ComplexF32}((8,), shift=false)
```
"""
struct FourierTransform{T, M} <: AbstractTransform{T}
    modes::M
    shift::Bool
end

function FourierTransform{T}(modes::Dims, shift::Bool = false) where {T}
    return FourierTransform{T, typeof(modes)}(modes, shift)
end

function Base.show(io::IO, ft::FourierTransform)
    print(io, "FourierTransform{", eltype(ft), "}(")
    print(io, ft.modes, ", shift=", ft.shift, ")")
    return nothing
end

Base.ndims(T::FourierTransform) = length(T.modes)

function transform(ft::FourierTransform, x::AbstractArray)
    complex_data = recursive_eltype(x, Val(true)) <: Complex
    res = complex_data ? fft(x, 1:ndims(ft)) : rfft(x, 1:ndims(ft))
    if ft.shift && ndims(ft) > 1
        res = fftshift(res, (1 + !complex_data):ndims(ft))
    end
    return res
end

function low_pass(ft::FourierTransform, x_fft::AbstractArray)
    return view(x_fft, (map(d -> 1:d, ft.modes)...), :, :)
end

truncate_modes(ft::FourierTransform, x_fft::AbstractArray) = low_pass(ft, x_fft)

function inverse(
        ft::FourierTransform, x_fft::AbstractArray{T, N}, x::AbstractArray{T2, N}
    ) where {T, T2, N}
    complex_data = recursive_eltype(x, Val(true)) <: Complex

    if ft.shift && ndims(ft) > 1
        x_fft = fftshift(x_fft, (1 + !complex_data):ndims(ft))
    end

    if complex_data
        return ifft(x_fft, 1:ndims(ft))
    else
        return real(irfft(x_fft, size(x, 1), 1:ndims(ft)))
    end
end

"""
    LaplaceBeltramiTransform{T}(basis::AbstractMatrix; mass = nothing)
    LaplaceBeltramiTransform(basis::AbstractMatrix; mass = nothing)
    LaplaceBeltramiTransform(basis::AbstractMatrix, projection::AbstractMatrix)

A spectral implementation of [`AbstractTransform`](@ref) for functions sampled at the
nodes of a mesh or point cloud, as used by [`NORM`](@ref). Data shaped as
`(nodes, channels, batches)` is projected onto the subspace spanned by the columns of
`basis`, which are typically the leading Laplace–Beltrami eigenfunctions of the geometry
(see [`laplace_beltrami_basis`](@ref)).

The forward transform is the ``L^2`` projection onto the basis,

```math
\\hat{x} = (\\Phi^\\top M \\Phi)^{-1} \\Phi^\\top M x,
```

and the inverse transform is the synthesis ``x = \\Phi \\hat{x}``. Without `mass`, ``M`` is
the identity and the projection is the least-squares fit `pinv(basis)`. Passing the mass
matrix of the discretization makes the coefficients approximate the continuous inner
product, so that they do not depend on how densely each region is sampled.

# Type Parameters

- `T`: Storage type of the basis and projection, `Float32` (default) or `Float64`.

# Arguments

- `basis::AbstractMatrix`: Basis functions sampled at the nodes, with size
  `(nodes, modes)`.
- `projection::AbstractMatrix`: Precomputed analysis operator with size `(modes, nodes)`,
  for callers that want to supply their own.

# Keywords

- `mass = nothing`: Mass matrix of the discretization, given either as a symmetric
  positive definite matrix, dense or sparse, or as the vector of a lumped (diagonal)
  mass matrix.

# Supported inputs

- The basis is converted to `T` first, and the projection is computed from the converted
  basis in `Float64`, so that analysis and synthesis use the same matrix.
- With `mass`, the columns of the converted basis must be numerically linearly
  independent: after weighting and scaling each column to unit length, the condition
  number must be below about `1 / (nodes * eps(T))`. Otherwise an `ArgumentError` is
  raised. Column scales do not matter. This requires at most as many modes as nodes.
  The mass is converted to `Float64`. Without `mass`, the projection is the
  minimum-norm least-squares fit.
- A matrix `mass` is factorized densely, which matches the dense setting of
  [`laplace_beltrami_basis`](@ref).

# Fields

- `basis`: Synthesis operator mapping coefficients to nodal values.
- `projection`: Analysis operator mapping nodal values to coefficients.

# Returns

- A configured `LaplaceBeltramiTransform{T}`.

# Examples

```jldoctest
julia> basis = [cospi(k * (i - 0.5f0) / 16) for i in 1:16, k in 0:3];

julia> tform = LaplaceBeltramiTransform(basis)
LaplaceBeltramiTransform{Float32}(nodes=16, modes=4)

julia> layer = OperatorConv(2 => 5, (4,), tform);

julia> ps, st = Lux.setup(Xoshiro(0), layer);

julia> size(first(layer(rand(Float32, 16, 2, 3), ps, st)))
(16, 5, 3)
```
"""
struct LaplaceBeltramiTransform{T, B <: AbstractMatrix{T}, P <: AbstractMatrix{T}} <:
    AbstractTransform{T}
    basis::B
    projection::P

    function LaplaceBeltramiTransform(
            basis::B, projection::P
        ) where {T, B <: AbstractMatrix{T}, P <: AbstractMatrix{T}}
        size(basis, 2) == size(projection, 1) || throw(
            DimensionMismatch(
                lazy"basis has $(size(basis, 2)) modes but projection has \
                     $(size(projection, 1))"
            )
        )
        size(basis, 1) == size(projection, 2) || throw(
            DimensionMismatch(
                lazy"basis has $(size(basis, 1)) nodes but projection has \
                     $(size(projection, 2))"
            )
        )
        return new{T, B, P}(basis, projection)
    end
end

function LaplaceBeltramiTransform{T}(
        basis::AbstractMatrix; mass = nothing
    ) where {T <: Union{Float32, Float64}}
    # The projection is computed from the stored basis, so that analysis and synthesis
    # use the same matrix.
    stored_basis = T.(basis)
    return LaplaceBeltramiTransform(stored_basis, T.(l2_projection(stored_basis, mass)))
end

function LaplaceBeltramiTransform(basis::AbstractMatrix; kwargs...)
    return LaplaceBeltramiTransform{Float32}(basis; kwargs...)
end

# The projection is computed in at least `Float64` and converted to `T` afterwards.
l2_projection(basis::AbstractMatrix, ::Nothing) = pinv(widen_float.(basis))
function l2_projection(basis::AbstractMatrix, mass::AbstractVector)
    return l2_projection(basis, Diagonal(sqrt.(Float64.(mass))), nothing)
end
function l2_projection(basis::AbstractMatrix, mass::AbstractMatrix)
    # Dense storage also accepts sparse finite element mass matrices.
    dense_mass = Matrix{Float64}(mass)
    return l2_projection(basis, cholesky(Hermitian(dense_mass)).U, nothing)
end

# Least-squares solution of `C * basis * coefficients ≈ C * x` for `C' * C = M`, by an
# SVD of the weighted basis with unit columns. Normalizing first makes the rank check
# independent of the column scales; the condition number must stay below the inverse
# precision of the stored basis.
function l2_projection(basis::AbstractMatrix, C::AbstractMatrix, ::Nothing)
    size(basis, 2) ≤ size(basis, 1) || throw(
        ArgumentError("with `mass`, the basis cannot have more modes than nodes")
    )
    weighted = C * widen_float.(basis)
    scales = sqrt.(vec(sum(abs2, weighted; dims = 1)))
    all(>(0), scales) || throw(ArgumentError("the basis has a zero column"))
    U, S, V = svd(weighted ./ scales')
    minimum(S) > size(basis, 1) * eps(float(eltype(basis))) * maximum(S) ||
        throw(ArgumentError("the basis columns are numerically linearly dependent"))
    return (V * Diagonal(inv.(S)) * U' * C) ./ scales
end

widen_float(x::Real) = float(promote_type(typeof(x), Float64))(x)

function Base.show(io::IO, lbt::LaplaceBeltramiTransform)
    print(io, "LaplaceBeltramiTransform{", eltype(lbt), "}(")
    print(io, "nodes=", size(lbt.basis, 1), ", modes=", size(lbt.basis, 2), ")")
    return nothing
end

Base.ndims(::LaplaceBeltramiTransform) = 1

function transform(lbt::LaplaceBeltramiTransform, x::AbstractArray{<:Any, 3})
    return apply_matrix(lbt.projection, x)
end

truncate_modes(::LaplaceBeltramiTransform, coefficients::AbstractArray) = coefficients

function inverse(
        lbt::LaplaceBeltramiTransform, coefficients::AbstractArray{<:Any, 3}, ::AbstractArray
    )
    return apply_matrix(lbt.basis, coefficients)
end
