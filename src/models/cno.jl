function CNOBlock(
        in_channels::Integer,
        out_channels::Integer,
        modes::Dims{N},
        activation = gelu;
        upsample_factor::Integer = 2,
    ) where {N}
    kernel = ntuple(Returns(3), N)
    return Chain(
        Conv(kernel, in_channels => out_channels; pad = SamePad()),
        CNOActivation(activation, upsample_factor),
    )
end

struct CNOActivation{F} <: AbstractLuxLayer
    activation::F
    upsample_factor::Int

    function CNOActivation(activation, upsample_factor::Integer)
        upsample_factor >= 1 ||
            throw(ArgumentError(lazy"upsample_factor must be at least 1, got $upsample_factor"))
        return new{typeof(activation)}(activation, Int(upsample_factor))
    end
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
    ConvolutionalNeuralOperator(modes, in_channels, out_channels, hidden_channels;
        num_layers=4, activation=gelu, upsample_factor=2)

Build the convolutional neural operator of [Raonic et al.](https://arxiv.org/abs/2302.01178).
Only the length of `modes` sets the spatial dimensionality. The model lifts the input
with a pointwise convolution, applies `num_layers` spatial convolution blocks, and
projects to `out_channels` with two pointwise convolutions. Each block and the
projection apply an activation between periodic sinc upsampling and low-pass
downsampling. A larger `upsample_factor` reduces aliasing, while a factor of `1`
applies the activation directly.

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
            CNOBlock(hidden_channels, hidden_channels, modes, activation; upsample_factor)
                for _ in 1:num_layers
        ]
    )
    projection = Chain(
        Conv(ones_kernel, hidden_channels => hidden_channels),
        CNOActivation(activation, upsample_factor),
        Conv(ones_kernel, hidden_channels => out_channels),
    )

    return ConvolutionalNeuralOperator(Chain(; lifting, cno_blocks, projection))
end
