function apply_pattern(
        x_tr::AbstractArray{T1, N}, weights::AbstractArray{T2, 3}
    ) where {T1, T2, N}
    x_size = size(x_tr)
    x_flat = reshape(x_tr, :, x_size[N - 1], x_size[N])

    x_flat_t = permutedims(x_flat, (2, 3, 1))                               # i x b x m
    x_weighted = permutedims(batched_mul(weights, x_flat_t), (3, 1, 2))     # m x o x b

    return reshape(x_weighted, x_size[1:(N - 2)]..., size(x_weighted)[2:3]...)
end

fast_activation_function(::typeof(tanh)) = tanh_fast
fast_activation_function(::typeof(sigmoid)) = sigmoid_fast
fast_activation_function(act) = act

function add_act(act, x1, x2)
    y = x1 .+ x2
    return fast_activation!!(fast_activation_function(act), y)
end

# `SubArray`s returned by `view` are not contiguous; some downstream kernels (e.g. FFTs)
# need a contiguous backing store, so materialize them.
contiguous(x::AbstractArray) = x
contiguous(x::SubArray) = copy(x)

@concrete struct Fix1 <: Function
    f
    x
end

Base.show(io::IO, f::Fix1) = print(io, "Fix1($(f.f), $(f.x))")

(f::Fix1)(args...) = f.f(f.x, args...)

function expand_pad_dims(pad_dims::Dims{N}) where {N}
    return ntuple(i -> isodd(i) ? 0 : pad_dims[i ÷ 2], 2N)
end

function meshgrid(args::AbstractVector...)
    return let N = length(args)
        stack(enumerate(args)) do (i, arg)
            new_shape = ones(Int, N)
            new_shape[i] = length(arg)
            repeat_sizes = collect(Int, map(length, args))
            repeat_sizes[i] = 1
            return repeat(contiguous(reshape(arg, new_shape...)), repeat_sizes...)
        end
    end
end

function decomposed_activation(f::F, x::Number) where {F}
    recursive_eltype(x) <: Complex && return Complex(f(real(x)), f(imag(x)))
    return f(x)
end

apply_complex((rfn, ifn), x::Number) = apply_complex(rfn, ifn, x)
function apply_complex(rfn, ifn, x::Number)
    @assert recursive_eltype(x) <: Complex "Expected a complex number, got \
                                            $(recursive_eltype(x))"
    rl, img = real(x), imag(x)
    return Complex(rfn(rl) - ifn(img), rfn(img) + ifn(rl))
end

# Apply `matrix` along the first dimension of `(spatial, channels, batches)` data.
function apply_matrix(matrix::AbstractMatrix, x::AbstractArray{<:Any, 3})
    y = matrix * reshape(x, size(x, 1), :)
    return reshape(y, size(matrix, 1), size(x, 2), size(x, 3))
end
