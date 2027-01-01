# 1. Axis-wise spectral convolution

function spectral_conv_axis(x, conv, ps, st, axis)
    D = ndims(x) - 2

    complex_data = recursive_eltype(x, Val(true)) <: Complex

    requested_modes = first(conv.tform.modes)

    available_modes = complex_data ? size(x, axis) : fld(size(x, axis), 2) + 1

    if requested_modes > available_modes
        throw(
            ArgumentError(
                "Axis $axis has only $available_modes Fourier modes, " *
                    "but $requested_modes modes were requested."
            )
        )
    end

    remaining = Tuple(i for i in 1:D if i != axis)

    perm = (axis, D + 1, remaining..., D + 2)

    x_perm = permutedims(x, perm)

    x_flat = reshape(
        x_perm,
        size(x_perm, 1),
        size(x_perm, 2),
        :
    )

    y_flat, st_new = conv(x_flat, ps, st)

    y_perm = reshape(
        y_flat,
        size(y_flat, 1),
        size(y_flat, 2),
        size(x_perm)[3:end]...
    )

    y = permutedims(y_perm, invperm(perm))

    return y, st_new
end


# 2. Factorized spectral convolution structure

@concrete struct FactorizedSpectralConv <:
    Lux.AbstractLuxContainerLayer{(:convs,)}

    convs <: Tuple
end


# 3. Factorized spectral convolution constructor

function FactorizedSpectralConv(
        ch::Pair{<:Integer, <:Integer},
        modes::Dims;
        kwargs...
    )
    @assert !isempty(modes)
    @assert all(>(0), modes)
    @assert first(ch) > 0
    @assert last(ch) > 0

    convs = map(modes) do m
        SpectralConv(ch, (m,); kwargs...)
    end

    return FactorizedSpectralConv(convs)
end


# 4. Factorized spectral convolution forward pass

function (layer::FactorizedSpectralConv)(x, ps, st)

    D = length(layer.convs)

    @assert ndims(x) == D + 2

    results = ntuple(D) do d
        spectral_conv_axis(
            x,
            layer.convs[d],
            ps.convs[d],
            st.convs[d],
            d
        )
    end

    outputs = map(first, results)
    states = map(last, results)

    y = reduce(+, outputs)

    return y, (convs = states,)
end


# 5. FFNO block: spectral convolution + MLP + residual

function FFNOBlock(
        channels::Integer,
        modes::Dims;
        activation = gelu,
        expansion::Real = 2
    )
    D = length(modes)

    hidden = round(Int, channels * expansion)

    kernel_size = ntuple(Returns(1), D)

    spectral = FactorizedSpectralConv(
        channels => channels, modes
    )

    mlp = Chain(
        Conv(kernel_size, channels => hidden, activation),
        Conv(kernel_size, hidden => channels, activation)
    )

    return Parallel(
        +,
        NoOpLayer(),
        Chain(spectral, mlp)
    )
end

# 6. Complete F-FNO model structure
"""
    FactorizedFourierNeuralOperator(
        modes::Dims,
        in_channels::Integer,
        out_channels::Integer,
        hidden_channels::Integer;
        num_layers::Integer = 4,
        activation = gelu,
        expansion::Real = 2,
        projection_channels::Integer = 2 * hidden_channels,
    ) -> FactorizedFourierNeuralOperator

Construct a factorized Fourier neural operator (F-FNO) using independent
one-dimensional spectral convolutions along each spatial dimension.

The model lifts the input to a hidden representation, applies a sequence
of factorized Fourier blocks with channel-wise feedforward networks and
residual connections, and projects the result to the output channels.

# Arguments

- `modes`: Number of retained Fourier modes along each spatial dimension. Supports one, two, or three spatial dimensions.
- `in_channels`: Number of input channels.
- `out_channels`: Number of output channels.
- `hidden_channels`: Width of the hidden representation.

# Keywords

- `num_layers`: Number of factorized Fourier blocks.
- `activation`: Activation function used in the feedforward and projection layers.
- `expansion`: Feedforward hidden width relative to `hidden_channels`.
- `projection_channels`: Hidden width of the projection network.

# Examples

```jldoctest
julia> ffno = FactorizedFourierNeuralOperator((3, 3), 2, 1, 8; num_layers=2);

julia> ps, st = Lux.setup(Xoshiro(42), ffno);

julia> x = rand(Float32, 8, 8, 2, 4);

julia> size(first(ffno(x, ps, st)))
(8, 8, 1, 4)
```
"""
@concrete struct FactorizedFourierNeuralOperator <:
    AbstractLuxWrapperLayer{:model}

    model <: AbstractLuxLayer
end


# 7. Complete F-FNO model constructor

function FactorizedFourierNeuralOperator(
        modes::Dims,
        in_channels::Integer,
        out_channels::Integer,
        hidden_channels::Integer;
        num_layers::Integer = 4,
        activation = gelu,
        expansion::Real = 2,
        projection_channels::Integer = 2 * hidden_channels
    )

    @assert 1 <= length(modes) <= 3 "FFNO supports only 1D, 2D, and 3D spatial inputs."
    @assert all(>(0), modes)
    @assert in_channels > 0
    @assert out_channels > 0
    @assert hidden_channels > 0
    @assert num_layers > 0
    @assert projection_channels > 0
    @assert isfinite(expansion) && expansion > 0
    @assert round(Int, hidden_channels * expansion) > 0
    D = length(modes)

    kernel_size = ntuple(Returns(1), D)

    lifting = Conv(
        kernel_size,
        in_channels => hidden_channels
    )

    block_tuple = ntuple(num_layers) do _
        FFNOBlock(
            hidden_channels,
            modes;
            activation,
            expansion
        )
    end

    blocks = Chain(block_tuple...)

    projection = Chain(
        Conv(
            kernel_size,
            hidden_channels => projection_channels,
            activation
        ),
        Conv(
            kernel_size,
            projection_channels => out_channels
        )
    )

    return FactorizedFourierNeuralOperator(
        Chain(; lifting, blocks, projection)
    )
end
