# All internal layers work on `(channels, points, batches)` arrays, so that `Dense` and
# `LayerNorm` act on the first dimension. `GNOT` permutes at its boundary.

function gnot_mlp(in_dims, hidden_dims, out_dims, num_layers, activation)
    return Chain(
        Dense(in_dims => hidden_dims, activation),
        [
            SkipConnection(Dense(hidden_dims => hidden_dims, activation), +) for
                _ in 1:num_layers
        ]...,
        Dense(hidden_dims => out_dims),
    )
end

# `(C, N, B)` to `(C ÷ H, N, H * B)`: one matrix per head and batch for `batched_mul`.
function split_heads(x::AbstractArray{<:Any, 3}, nheads::Int)
    C, N, B = size(x)
    heads = reshape(x, C ÷ nheads, nheads, N, B)
    return reshape(permutedims(heads, (1, 3, 2, 4)), C ÷ nheads, N, nheads * B)
end

function merge_heads(x::AbstractArray{<:Any, 3}, nheads::Int)
    D, N, HB = size(x)
    heads = reshape(x, D, N, nheads, HB ÷ nheads)
    return reshape(permutedims(heads, (1, 3, 2, 4)), D * nheads, N, HB ÷ nheads)
end

# Attention with weights `qₜ ⋅ kₛ / Σₛ′ qₜ ⋅ kₛ′`, evaluated without forming the
# `points × points` weight matrix. `q` is `(D, N, HB)`; `k` and `v` are `(D, M, HB)`.
function normalized_attention(q, k, v)
    context = batched_mul(v, permutedims(k, (2, 1, 3)))
    normalizer = sum(q .* sum(k; dims = 2); dims = 1)
    return batched_mul(context, q) ./ normalizer
end

@concrete struct LinearAttention <:
    AbstractLuxContainerLayer{(:query, :keys, :values, :proj)}
    query
    keys
    values
    proj
    nheads::Int
end

function LinearAttention(dims::Integer, num_inputs::Integer; nheads::Integer = 1)
    projections() = Parallel(nothing, ntuple(_ -> Dense(dims => dims), num_inputs)...)
    return LinearAttention(
        Dense(dims => dims), projections(), projections(), Dense(dims => dims), nheads
    )
end

# `x` holds the queries and `ys` is a tuple with one key/value source per input.
function (layer::LinearAttention)((x, ys)::Tuple{<:Any, <:Tuple}, ps, st::NamedTuple)
    q, st_query = layer.query(x, ps.query, st.query)
    ks, st_keys = layer.keys(ys, ps.keys, st.keys)
    vs, st_values = layer.values(ys, ps.values, st.values)

    nheads = layer.nheads
    q_heads = softmax(split_heads(q, nheads); dims = 1)
    attended = map(ks, vs) do k, v
        k_heads = softmax(split_heads(k, nheads); dims = 1)
        return normalized_attention(q_heads, k_heads, split_heads(v, nheads))
    end

    y, st_proj = layer.proj(
        merge_heads(q_heads .+ reduce(+, attended), nheads), ps.proj, st.proj
    )
    return y, (; query = st_query, keys = st_keys, values = st_values, proj = st_proj)
end

# `gate` is `(experts, N, B)` and sums to one over the experts.
function mix_experts(gate::AbstractArray{<:Any, 3}, outputs::Tuple)
    mixed = view(gate, 1:1, :, :) .* first(outputs)
    for e in 2:length(outputs)
        mixed = mixed .+ view(gate, e:e, :, :) .* outputs[e]
    end
    return mixed
end

@concrete struct GNOTBlock <: AbstractLuxContainerLayer{
        (
            :gate, :cross_norm, :branch_norms, :cross_attention, :cross_experts,
            :cross_experts_norm, :self_norm, :self_attention, :self_experts,
            :self_experts_norm,
        ),
    }
    gate
    cross_norm
    branch_norms
    cross_attention
    cross_experts
    cross_experts_norm
    self_norm
    self_attention
    self_experts
    self_experts_norm
end

function GNOTBlock(
        channels::Integer, num_inputs::Integer, space_dim::Integer;
        num_heads::Integer = 1, num_experts::Integer = 1, mlp_ratio::Integer = 4,
        activation = gelu,
    )
    inner = channels * mlp_ratio
    # The singleton makes `scale` and `bias` `(channels, 1, 1)`, the rank of the
    # `(channels, points, batch)` input.
    norm() = LayerNorm((channels, 1); dims = 1)
    experts() = Parallel(
        nothing,
        ntuple(
            _ -> Chain(Dense(channels => inner, activation), Dense(inner => channels)),
            num_experts,
        )...,
    )
    gate = Chain(
        Dense(space_dim => inner, activation),
        Dense(inner => inner, activation),
        Dense(inner => num_experts),
    )

    return GNOTBlock(
        gate,
        norm(),
        Parallel(nothing, ntuple(_ -> norm(), num_inputs)...),
        LinearAttention(channels, num_inputs; nheads = num_heads),
        experts(),
        norm(),
        norm(),
        LinearAttention(channels, 1; nheads = num_heads),
        experts(),
        norm(),
    )
end

# Maps `(x, ys, pos)` to `(x, ys, pos)` so that blocks compose in a `Chain`.
function (block::GNOTBlock)((x, ys, pos)::Tuple{<:Any, <:Tuple, <:Any}, ps, st::NamedTuple)
    scores, st_gate = block.gate(pos, ps.gate, st.gate)
    gate = softmax(scores; dims = 1)

    q, st_cross_norm = block.cross_norm(x, ps.cross_norm, st.cross_norm)
    zs, st_branch_norms = block.branch_norms(ys, ps.branch_norms, st.branch_norms)
    attended, st_cross_attention = block.cross_attention(
        (q, zs), ps.cross_attention, st.cross_attention
    )
    x = x .+ attended

    outputs, st_cross_experts = block.cross_experts(
        x, ps.cross_experts, st.cross_experts
    )
    mixed, st_cross_experts_norm = block.cross_experts_norm(
        mix_experts(gate, outputs), ps.cross_experts_norm, st.cross_experts_norm
    )
    x = x .+ mixed

    q, st_self_norm = block.self_norm(x, ps.self_norm, st.self_norm)
    attended, st_self_attention = block.self_attention(
        (q, (q,)), ps.self_attention, st.self_attention
    )
    x = x .+ attended

    outputs, st_self_experts = block.self_experts(x, ps.self_experts, st.self_experts)
    mixed, st_self_experts_norm = block.self_experts_norm(
        mix_experts(gate, outputs), ps.self_experts_norm, st.self_experts_norm
    )
    x = x .+ mixed

    return (x, ys, pos), (;
            gate = st_gate,
            cross_norm = st_cross_norm,
            branch_norms = st_branch_norms,
            cross_attention = st_cross_attention,
            cross_experts = st_cross_experts,
            cross_experts_norm = st_cross_experts_norm,
            self_norm = st_self_norm,
            self_attention = st_self_attention,
            self_experts = st_self_experts,
            self_experts_norm = st_self_experts_norm,
        )
end

@doc raw"""
    GNOT(
        in_channels, branch_channels::Dims, out_channels;
        hidden_channels = 64, space_dim = in_channels, num_layers = 3, num_heads = 1,
        num_experts = 1, mlp_ratio = 4, mlp_layers = 3, activation = gelu
    ) -> GNOT

Construct a General Neural Operator Transformer [1]. The model evaluates the output
function at a set of query points by attending to any number of input functions, each
sampled on its own set of points, so neither the query points nor the input functions
need to lie on a regular grid.

Each block updates the embedded query points with a normalized linear cross-attention
over the embedded input functions, followed by a normalized linear self-attention. Both
attentions cost time linear in the number of points. After each attention, a mixture of
`num_experts` multilayer perceptrons is applied, weighted per point by a gating network
that sees only the coordinates of the query point.

# Arguments

- `in_channels`: Number of channels of the query points. The first `space_dim` channels
  are the coordinates; global parameters of the sample can be appended as further channels.
- `branch_channels::Dims`: Number of channels of each input function. At least one input
  function is required. An input function is usually sampled as its coordinates
  concatenated with its values.
- `out_channels`: Number of channels of the output function.

# Keywords

- `hidden_channels = 64`: Width of the embeddings. Must be divisible by `num_heads`.
- `space_dim = in_channels`: Number of leading query channels passed to the gating
  networks.
- `num_layers = 3`: Number of attention blocks.
- `num_heads = 1`: Number of attention heads.
- `num_experts = 1`: Number of expert multilayer perceptrons mixed by the gating networks.
- `mlp_ratio = 4`: Ratio of the hidden width of the expert and gating networks to
  `hidden_channels`.
- `mlp_layers = 3`: Number of residual hidden layers in the embedding and output
  multilayer perceptrons.
- `activation = gelu`: Activation function. The reference implementation uses the exact
  form `NNlib.gelu_erf`.

# Returns

- A `GNOT` Lux layer accepting `(x, fs)`.

# Input and Output Dimensions

- `x`: Query points of shape `(points, in_channels, batches)`.
- `fs`: Tuple with one array per input function, of shape
  `(pointsᵢ, branch_channels[i], batches)`. The number of points may differ between input
  functions and from the number of query points.

The output has shape `(points, out_channels, batches)`.

All samples of a batch share their numbers of points, and every point takes part in the
attention. Padding is therefore not masked.

# References

[1] Zhongkai Hao and Zhengyi Wang and Hang Su and Chengyang Ying and Yinpeng Dong and
Songming Liu and Ze Cheng and Jian Song and Jun Zhu, "GNOT: A General Neural Operator
Transformer for Operator Learning", doi: https://arxiv.org/abs/2302.14376

# Examples

```jldoctest
julia> gnot = GNOT(2, (3, 1), 1; hidden_channels=16, num_layers=2, num_heads=2, num_experts=2);

julia> ps, st = Lux.setup(Xoshiro(0), gnot);

julia> x = rand(Float32, 50, 2, 4);

julia> f1 = rand(Float32, 30, 3, 4);

julia> f2 = rand(Float32, 20, 1, 4);

julia> size(first(gnot((x, (f1, f2)), ps, st)))
(50, 1, 4)
```
"""
@concrete struct GNOT <:
    AbstractLuxContainerLayer{(:trunk, :branches, :blocks, :projection)}
    trunk
    branches
    blocks
    projection
    space_dim::Int
    num_inputs::Int
end

function GNOT(
        in_channels::Integer, branch_channels::Dims, out_channels::Integer;
        hidden_channels::Integer = 64,
        space_dim::Integer = in_channels,
        num_layers::Integer = 3,
        num_heads::Integer = 1,
        num_experts::Integer = 1,
        mlp_ratio::Integer = 4,
        mlp_layers::Integer = 3,
        activation = gelu,
    )
    in_channels > 0 ||
        throw(ArgumentError(lazy"in_channels must be positive, got $in_channels"))
    !isempty(branch_channels) && all(>(0), branch_channels) || throw(
        ArgumentError(
            lazy"branch_channels must hold at least one positive width, got $branch_channels"
        )
    )
    out_channels > 0 ||
        throw(ArgumentError(lazy"out_channels must be positive, got $out_channels"))
    hidden_channels > 0 ||
        throw(ArgumentError(lazy"hidden_channels must be positive, got $hidden_channels"))
    0 < space_dim <= in_channels || throw(
        ArgumentError(
            lazy"space_dim must be between 1 and in_channels = $in_channels, got $space_dim"
        )
    )
    num_layers > 0 ||
        throw(ArgumentError(lazy"num_layers must be positive, got $num_layers"))
    num_heads > 0 && hidden_channels % num_heads == 0 || throw(
        ArgumentError(
            lazy"num_heads must be positive and divide hidden_channels = $hidden_channels, got $num_heads"
        )
    )
    num_experts > 0 ||
        throw(ArgumentError(lazy"num_experts must be positive, got $num_experts"))
    mlp_ratio > 0 ||
        throw(ArgumentError(lazy"mlp_ratio must be positive, got $mlp_ratio"))
    mlp_layers >= 0 ||
        throw(ArgumentError(lazy"mlp_layers must be nonnegative, got $mlp_layers"))

    num_inputs = length(branch_channels)
    embedding(channels) = gnot_mlp(
        channels, hidden_channels, hidden_channels, mlp_layers, activation
    )
    blocks = Chain(
        [
            GNOTBlock(
                hidden_channels, num_inputs, space_dim;
                num_heads, num_experts, mlp_ratio, activation,
            ) for _ in 1:num_layers
        ]...,
    )
    projection = gnot_mlp(
        hidden_channels, hidden_channels, out_channels, mlp_layers, activation
    )

    return GNOT(
        embedding(in_channels),
        Parallel(nothing, map(embedding, branch_channels)...),
        blocks,
        projection,
        space_dim,
        num_inputs,
    )
end

function (model::GNOT)(
        (x, fs)::Tuple{<:AbstractArray{<:Any, 3}, <:Tuple}, ps, st::NamedTuple
    )
    length(fs) == model.num_inputs || throw(
        ArgumentError(
            lazy"expected $(model.num_inputs) input functions, got $(length(fs))"
        )
    )

    points = permutedims(x, (2, 1, 3))
    pos = points[1:model.space_dim, :, :]

    h, st_trunk = model.trunk(points, ps.trunk, st.trunk)
    zs, st_branches = model.branches(
        map(f -> permutedims(f, (2, 1, 3)), fs), ps.branches, st.branches
    )
    (h, _, _), st_blocks = model.blocks((h, zs, pos), ps.blocks, st.blocks)
    y, st_projection = model.projection(h, ps.projection, st.projection)

    return permutedims(y, (2, 1, 3)), (;
            trunk = st_trunk,
            branches = st_branches,
            blocks = st_blocks,
            projection = st_projection,
        )
end
