function complex_affine(xr, xi, wr, wi, br, bi)
    yr = batched_mul(wr, xr) .- batched_mul(wi, xi) .+ br
    yi = batched_mul(wr, xi) .+ batched_mul(wi, xr) .+ bi

    return yr, yi
end

function softshrink(x, λ)
    λx = convert(typeof(x), λ)

    return ifelse(
        iszero(λ),
        x,
        sign(x) * max(abs(x) - λx, zero(x))
    )
end

function spectral_mlp(z, ps, λ)
    zr = real.(z)
    zi = imag.(z)

    hr, hi = complex_affine(
        zr, zi,
        ps.Wr1, ps.Wi1,
        ps.br1, ps.bi1
    )

    hr = relu.(hr)
    hi = relu.(hi)

    yr, yi = complex_affine(
        hr, hi,
        ps.Wr2, ps.Wi2,
        ps.br2, ps.bi2
    )

    yr = softshrink.(yr, λ)
    yi = softshrink.(yi, λ)

    return complex.(yr, yi)
end

function afno_mixer(x, ps, B, λ)
    T = recursive_eltype(x, Val(true))

    if T === Float16
        x32 = Float32.(x)
        ps32 = map(p -> Float32.(p), ps)

        y32 = afno_mixer_impl(x32, ps32, B, λ)

        return Float16.(y32)
    end

    return afno_mixer_impl(x, ps, B, λ)
end


function afno_mixer_impl(x, ps, B, λ)
    spatial_dims = 1:(ndims(x) - 2)

    L = prod(size(x)[1:(end - 2)])
    scale = convert(eltype(x), sqrt(L))

    z = rfft(x, spatial_dims) ./ scale

    C = size(x, ndims(x) - 1)
    N = size(x, ndims(x))
    D = C ÷ B
    F = prod(size(z)[1:(end - 2)])

    z_blocks = reshape(z, F, D, B, N)
    z_perm = permutedims(z_blocks, (2, 1, 4, 3))
    z_flat = reshape(z_perm, D, F * N, B)

    y_flat = spectral_mlp(z_flat, ps, λ)

    y_perm = reshape(y_flat, D, F, N, B)
    y_blocks = permutedims(y_perm, (2, 1, 4, 3))
    y_fft = reshape(y_blocks, size(z))

    y = irfft(y_fft, size(x, 1), spatial_dims) .* scale

    return x .+ y
end


struct AFNOSpectralMixing{T <: AbstractFloat} <: AbstractLuxLayer
    channels::Int
    num_blocks::Int
    expansion::Int
    sparsity_threshold::T

    function AFNOSpectralMixing(
            channels::Integer,
            num_blocks::Integer,
            expansion::Integer,
            sparsity_threshold::Real
        )

        channels > 0 ||
            throw(ArgumentError("channels must be positive"))

        num_blocks > 0 ||
            throw(ArgumentError("num_blocks must be positive"))

        channels % num_blocks == 0 ||
            throw(
            ArgumentError(
                "channels must be divisible by num_blocks"
            )
        )

        expansion > 0 ||
            throw(ArgumentError("expansion must be positive"))

        λ = float(sparsity_threshold)

        isfinite(λ) && λ >= 0 ||
            throw(
            ArgumentError(
                "sparsity_threshold must be finite and nonnegative"
            )
        )

        return new{typeof(λ)}(
            channels, num_blocks, expansion, λ
        )
    end
end

function LuxCore.initialparameters(
        rng::AbstractRNG, layer::AFNOSpectralMixing
    )

    B = layer.num_blocks
    D = layer.channels ÷ B
    M = D * layer.expansion

    return (;
        Wr1 = 0.1f0 .* randn(rng, Float32, M, D, B),
        Wi1 = 0.1f0 .* randn(rng, Float32, M, D, B),

        br1 = zeros(Float32, M, 1, B),
        bi1 = zeros(Float32, M, 1, B),

        Wr2 = 0.1f0 .* randn(rng, Float32, D, M, B),
        Wi2 = 0.1f0 .* randn(rng, Float32, D, M, B),

        br2 = zeros(Float32, D, 1, B),
        bi2 = zeros(Float32, D, 1, B),
    )
end

function LuxCore.initialstates(
        ::AbstractRNG, ::AFNOSpectralMixing
    )
    return (;)
end

function LuxCore.parameterlength(layer::AFNOSpectralMixing)
    B = layer.num_blocks
    D = layer.channels ÷ B
    M = D * layer.expansion

    return 4 * B * D * M + 2 * B * (M + D)
end

function (layer::AFNOSpectralMixing)(x, ps, st)
    ndims(x) >= 3 ||
        throw(
        ArgumentError(
            "Expected at least one spatial dimension"
        )
    )

    C = size(x, ndims(x) - 1)

    C == layer.channels ||
        throw(
        ArgumentError(
            "Expected $(layer.channels) channels, got $C"
        )
    )

    y = afno_mixer(
        x, ps,
        layer.num_blocks,
        layer.sparsity_threshold
    )

    return y, st
end


function apply_channelwise(x, layer, ps, st)
    n = ndims(x)

    perm = (n - 1, (1:(n - 2))..., n)

    x_perm = permutedims(x, perm)

    y_perm, st_new = layer(x_perm, ps, st)

    y = permutedims(y_perm, invperm(perm))

    return y, st_new
end

function apply_channelwise(x, layer::LayerNorm, ps, st)
    N = ndims(x)

    perm = (N - 1, ntuple(identity, N - 2)..., N)

    x_perm = permutedims(x, perm)

    perm_shape = size(x_perm)

    x_flat = reshape(x_perm, perm_shape[1], :)

    y_flat, st_new = layer(x_flat, ps, st)

    y_perm = reshape(y_flat, perm_shape)

    return permutedims(y_perm, invperm(perm)), st_new
end


@concrete struct AFNOBlock <:
    AbstractLuxContainerLayer{(:norm1, :spectral, :norm2, :mlp)}

    norm1
    spectral
    norm2
    mlp
end

function AFNOBlock(
        channels::Integer;
        num_blocks::Integer = 4,
        expansion::Integer = 2,
        mlp_ratio::Integer = 4,
        sparsity_threshold = 0.01f0,
        activation = gelu
    )

    mlp_ratio > 0 ||
        throw(ArgumentError("mlp_ratio must be positive"))

    spectral = AFNOSpectralMixing(
        channels,
        num_blocks,
        expansion,
        sparsity_threshold
    )

    norm1 = LayerNorm((channels,); dims = 1)
    norm2 = LayerNorm((channels,); dims = 1)

    mlp = Chain(
        Dense(channels => channels * mlp_ratio, activation),
        Dense(channels * mlp_ratio => channels)
    )

    return AFNOBlock(norm1, spectral, norm2, mlp)
end

function (block::AFNOBlock)(x, ps, st)
    x = eltype(x) <: Integer ? Float32.(x) : x

    v, st1 = apply_channelwise(
        x, block.norm1, ps.norm1, st.norm1
    )

    u, st2 = block.spectral(
        v, ps.spectral, st.spectral
    )

    u = u .+ x

    v2, st3 = apply_channelwise(
        u, block.norm2, ps.norm2, st.norm2
    )

    h, st4 = apply_channelwise(
        v2, block.mlp, ps.mlp, st.mlp
    )

    y = u .+ h

    return y, (;
            norm1 = st1,
            spectral = st2,
            norm2 = st3,
            mlp = st4,
        )
end


@doc raw"""
    AdaptiveFourierNeuralOperator(
        in_channels, out_channels, hidden_channels;
        num_layers = 4, num_blocks = 4, expansion = 2,
        mlp_ratio = 4, sparsity_threshold = 0.01f0,
        activation = gelu
    )

Adaptive Fourier Neural Operator (AFNO) using block-diagonal complex-valued
spectral mixing and soft-thresholding in the Fourier domain.

## Arguments

- `in_channels`: Number of input channels.
- `out_channels`: Number of output channels.
- `hidden_channels`: Number of hidden channels. Must be divisible by
  `num_blocks`.

## Keyword Arguments

- `num_layers`: Number of AFNO blocks.
- `num_blocks`: Number of independent spectral channel blocks.
- `expansion`: Expansion factor of the spectral MLP.
- `mlp_ratio`: Expansion factor of the spatial MLP.
- `sparsity_threshold`: Nonnegative soft-thresholding parameter. Setting it to zero disables spectral sparsification.
- `activation`: Activation function used in the lifting, projection,
  and spatial MLP layers.

## Input and Output

The input must have shape `(spatial_dims..., in_channels, batch_size)`.
The output has shape `(spatial_dims..., out_channels, batch_size)`.

The model preserves spatial resolution and supports multidimensional
spatial inputs.

When using Reactant, spatial dimensionality is currently limited to
three due to the underlying FFT implementation. Native CPU execution
supports higher-dimensional spatial inputs.

For Float16 inputs, the spectral mixer temporarily promotes its
inputs and parameters to Float32 for Fourier transforms and spectral
mixing. The output is converted back to Float16.

# Examples

```jldoctest
julia> afno = AdaptiveFourierNeuralOperator(2, 1, 8; num_layers=2, num_blocks=4);

julia> ps, st = Lux.setup(Xoshiro(42), afno);

julia> size(first(afno(rand(Float32, 16, 16, 2, 1), ps, st)))
(16, 16, 1, 1)
```

## References

- Guibas et al., *Adaptive Fourier Neural Operators:
  Efficient Token Mixers for Transformers*.
  [arXiv:2111.13587](https://arxiv.org/abs/2111.13587).
"""
@concrete struct AdaptiveFourierNeuralOperator <:
    AbstractLuxContainerLayer{(:lifting, :blocks, :projection)}

    lifting
    blocks
    projection
end

function AdaptiveFourierNeuralOperator(
        in_channels::Integer,
        out_channels::Integer,
        hidden_channels::Integer;
        num_layers::Integer = 4,
        num_blocks::Integer = 4,
        expansion::Integer = 2,
        mlp_ratio::Integer = 4,
        sparsity_threshold = 0.01f0,
        activation = gelu
    )

    in_channels > 0 ||
        throw(ArgumentError("in_channels must be positive"))

    out_channels > 0 ||
        throw(ArgumentError("out_channels must be positive"))

    hidden_channels > 0 ||
        throw(ArgumentError("hidden_channels must be positive"))

    num_layers > 0 ||
        throw(ArgumentError("num_layers must be positive"))

    lifting = Chain(
        Dense(in_channels => 2 * hidden_channels, activation),
        Dense(2 * hidden_channels => hidden_channels)
    )

    blocks = Chain(
        [
            AFNOBlock(
                hidden_channels;
                num_blocks,
                expansion,
                mlp_ratio,
                sparsity_threshold,
                activation
            ) for _ in 1:num_layers
        ]...
    )

    projection = Chain(
        Dense(hidden_channels => 2 * hidden_channels, activation),
        Dense(2 * hidden_channels => out_channels)
    )

    return AdaptiveFourierNeuralOperator(
        lifting, blocks, projection
    )
end

function (model::AdaptiveFourierNeuralOperator)(x, ps, st)
    v, st1 = apply_channelwise(
        x, model.lifting,
        ps.lifting, st.lifting
    )

    v, st2 = model.blocks(
        v, ps.blocks, st.blocks
    )

    y, st3 = apply_channelwise(
        v, model.projection,
        ps.projection, st.projection
    )

    return y, (;
            lifting = st1,
            blocks = st2,
            projection = st3,
        )
end
