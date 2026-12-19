"""
    CNOBlock(
        in_channels::Integer,
        out_channels::Integer,
        modes::Dims{N},
        activation = gelu;
        upsample_factor::Integer = 2,
    ) where {N}

A single Convolutional Neural Operator (CNO) block.

Each block applies a `3×(…×3)` convolution followed by the CNO activation operator: the
signal is upsampled by `upsample_factor` with band-limited (sinc) interpolation, the
activation is applied pointwise at the higher resolution, and the result is low-pass
filtered and downsampled back to the input resolution. Filtering before downsampling
reduces the aliasing of the harmonics the activation creates. How much is left depends on
`upsample_factor`: the finer grid has to carry every harmonic that matters, so a larger
factor leaves less. The default of `2` is exact for a quadratic activation and leaves a
spurious low frequency for a fifth power, which a factor of `3` removes.

Resampling uses the FFT, so the spatial dimensions are treated as periodic.

## Arguments

  - `in_channels`: Number of input channels.
  - `out_channels`: Number of output channels.
  - `modes`: Spatial dimensions tuple (length = data dimensionality). Only the length is
    used to set the kernel dimensionality.
  - `activation`: Pointwise activation applied at the upsampled resolution.

## Keyword Arguments

  - `upsample_factor`: Integer upsampling factor of the activation operator, at least `1`.
    A factor of `1` applies the activation pointwise. Default is `2`.

## References

[1] Raonic et al., "Convolutional Neural Operators for robust and accurate learning of
PDEs," NeurIPS 2023. https://arxiv.org/abs/2302.01178
"""
@concrete struct CNOBlock <: AbstractLuxWrapperLayer{:model}
    model
end

function CNOBlock(
        in_channels::Integer,
        out_channels::Integer,
        modes::Dims{N},
        activation = gelu;
        upsample_factor::Integer = 2,
    ) where {N}
    kernel = ntuple(Returns(3), N)
    return CNOBlock(
        Chain(
            Conv(kernel, in_channels => out_channels; pad = SamePad()),
            CNOActivation(activation, checked_upsample_factor(upsample_factor)),
        ),
    )
end

@concrete struct CNOActivation <: AbstractLuxLayer
    activation
    upsample_factor::Int
end

function checked_upsample_factor(upsample_factor::Integer)
    upsample_factor >= 1 || throw(
        ArgumentError("upsample_factor must be at least 1, got $upsample_factor")
    )
    return upsample_factor
end

function (act::CNOActivation)(x::AbstractArray{T, M}, _, st::NamedTuple) where {T, M}
    sz = size(x)[1:(M - 2)]
    y = act.activation.(spectral_resample(x, sz .* act.upsample_factor))
    return spectral_resample(y, sz), st
end

# Band-limited resampling of the spatial dimensions of `x` to size `sz`. Frequencies at or
# above the lower of the two Nyquist limits are dropped.
function spectral_resample(x::AbstractArray{T}, sz::Dims{N}) where {T, N}
    in_sz = size(x)[1:N]
    in_sz == sz && return x
    x_fft = resize_half_spectrum(rfft(x, 1:N), first(in_sz), first(sz))
    for d in 2:N
        x_fft = resize_full_spectrum(x_fft, d, sz[d])
    end
    y = irfft(x_fft, first(sz), 1:N)
    return y .* T(length(y) / length(x))
end

function select_range(x::AbstractArray, d::Int, r::AbstractUnitRange)
    return x[ntuple(i -> i == d ? r : Colon(), ndims(x))...]
end

function resize_half_spectrum(x_fft::AbstractArray, n::Int, m::Int)
    # An axis that keeps its length keeps every mode it can represent, Nyquist included.
    n == m && return x_fft
    k = (min(n, m) - 1) ÷ 2
    return pad_constant(select_range(x_fft, 1, 1:(k + 1)), (0, m ÷ 2 - k), false; dims = 1)
end

function resize_full_spectrum(x_fft::AbstractArray, d::Int, m::Int)
    n = size(x_fft, d)
    n == m && return x_fft
    k = (min(n, m) - 1) ÷ 2
    pos = pad_constant(select_range(x_fft, d, 1:(k + 1)), (0, m - 2k - 1), false; dims = d)
    # With one or two points there is no negative frequency to carry over, and tracing an
    # empty slice is an error under Reactant.
    k == 0 && return pos
    return cat(pos, select_range(x_fft, d, (n - k + 1):n); dims = d)
end

"""
    ConvolutionalNeuralOperator(
        modes::Dims{N},
        in_channels::Integer,
        out_channels::Integer,
        hidden_channels::Integer;
        num_layers::Integer = 4,
        activation = gelu,
        upsample_factor::Integer = 2,
    ) where {N}

Convolutional Neural Operator (CNO) for learning PDE solution operators.

CNO applies a sequence of resolution-preserving blocks. Each block is a convolution
followed by an activation that keeps aliasing down: the signal is upsampled with
band-limited (sinc) interpolation, the activation is applied at the higher resolution, and
the result is low-pass filtered and downsampled back. `upsample_factor` sets how much
aliasing is left, and a factor of `1` makes the activation pointwise. Resampling uses the
FFT, so the spatial dimensions are treated as periodic.

**Architecture**:
1. **Lifting** `Conv(1×…×1)`: maps `in_channels => hidden_channels`
2. **CNO blocks** × `num_layers`: each is a conv followed by an anti-aliased activation
3. **Projection**: `Conv(1×…×1)`, anti-aliased activation, `Conv(1×…×1)`, mapping to
   `out_channels`

## Arguments

  - `modes`: Spatial size tuple (length `d` for d-dimensional data). Only its length
    matters, kept consistent with the FNO API.
  - `in_channels`: Number of input channels.
  - `out_channels`: Number of output channels.
  - `hidden_channels`: Number of channels inside the CNO blocks.

## Keyword Arguments

  - `num_layers`: Number of `CNOBlock` layers. Default is `4`.
  - `activation`: Activation function used by the anti-aliased activations. Default is
    `gelu`.
  - `upsample_factor`: Upsampling factor of the activations, at least `1`. A factor of `1`
    applies them pointwise. Default is `2`.

## References

[1] Raonic et al., "Convolutional Neural Operators for robust and accurate learning of
PDEs," NeurIPS 2023. https://arxiv.org/abs/2302.01178

## Example

```jldoctest
julia> cno = ConvolutionalNeuralOperator((16,), 1, 1, 32; num_layers=3);

julia> ps, st = Lux.setup(Xoshiro(), cno);

julia> u = rand(Float32, 64, 1, 5);

julia> size(first(cno(u, ps, st)))
(64, 1, 5)
```
"""
@concrete struct ConvolutionalNeuralOperator <: AbstractLuxWrapperLayer{:model}
    model <: AbstractLuxLayer
end

function ConvolutionalNeuralOperator(
        modes::Dims{N},
        in_channels::Integer,
        out_channels::Integer,
        hidden_channels::Integer;
        num_layers::Integer = 4,
        activation = gelu,
        upsample_factor::Integer = 2,
    ) where {N}
    ones_kernel = ntuple(Returns(1), N)

    lifting = Conv(ones_kernel, in_channels => hidden_channels)

    cno_blocks = Chain(
        [
            CNOBlock(
                hidden_channels, hidden_channels, modes, activation; upsample_factor,
            ) for _ in 1:num_layers
        ]...,
    )

    projection = Chain(
        Conv(ones_kernel, hidden_channels => hidden_channels),
        CNOActivation(activation, checked_upsample_factor(upsample_factor)),
        Conv(ones_kernel, hidden_channels => out_channels),
    )

    return ConvolutionalNeuralOperator(Chain(; lifting, cno_blocks, projection))
end
