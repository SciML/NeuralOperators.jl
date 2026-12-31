using NeuralOperators, Test
using NeuralOperators: LinearAttention
using LinearAlgebra: dot

include("../shared_testsetup.jl")

dense_reference(ps, x) = reshape(
    ps.weight * reshape(x, size(x, 1), :) .+ ps.bias, :, size(x, 2), size(x, 3)
)

softmax_reference(x) = exp.(x) ./ sum(exp, x)

# `LinearAttention` written per batch, head and query point, forming every attention
# weight explicitly. Arrays are `(channels, points, batches)`.
function linear_attention_reference(layer, (x, ys), ps)
    C, N, B = size(x)
    D = C ÷ layer.nheads

    q = dense_reference(ps.query, x)
    ks = [dense_reference(ps.keys[i], ys[i]) for i in eachindex(ys)]
    vs = [dense_reference(ps.values[i], ys[i]) for i in eachindex(ys)]

    out = zero(q)
    for b in 1:B, h in 1:layer.nheads, t in 1:N
        channels = ((h - 1) * D + 1):(h * D)
        qt = softmax_reference(q[channels, t, b])
        out[channels, t, b] .= qt
        for (k, v) in zip(ks, vs)
            weights = [dot(qt, softmax_reference(k[channels, s, b])) for s in axes(k, 2)]
            weights ./= sum(weights)
            for s in axes(k, 2)
                out[channels, t, b] .+= weights[s] .* v[channels, s, b]
            end
        end
    end
    return dense_reference(ps.proj, out)
end

# Parameters of a multi-expert model whose experts all equal those of `ps_single`.
function share_experts(ps_multi, ps_single)
    blocks = map(ps_multi.blocks, ps_single.blocks) do multi, single
        return merge(
            single,
            (;
                gate = multi.gate,
                cross_experts = map(Returns(only(single.cross_experts)), multi.cross_experts),
                self_experts = map(Returns(only(single.self_experts)), multi.self_experts),
            ),
        )
    end
    return merge(ps_single, (; blocks))
end

@testset "GNOT" begin
    rng = StableRNG(12345)

    @testset "Constructor validation" begin
        @test_throws ArgumentError GNOT(0, (2,), 1)
        @test_throws ArgumentError GNOT(2, (), 1)
        @test_throws ArgumentError GNOT(2, (2, 0), 1)
        @test_throws ArgumentError GNOT(2, (2,), 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; hidden_channels = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; space_dim = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; space_dim = 3)
        @test_throws ArgumentError GNOT(2, (2,), 1; num_layers = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; num_heads = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; hidden_channels = 8, num_heads = 3)
        @test_throws ArgumentError GNOT(2, (2,), 1; num_experts = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; mlp_ratio = 0)
        @test_throws ArgumentError GNOT(2, (2,), 1; mlp_layers = -1)
    end

    @testset "Input validation" begin
        model = GNOT(2, (3, 1), 1; hidden_channels = 8, num_layers = 1)
        ps, st = Lux.setup(rng, model)
        x = rand(rng, Float32, 6, 2, 2)
        f1 = rand(rng, Float32, 5, 3, 2)
        f2 = rand(rng, Float32, 4, 1, 2)

        @test_throws ArgumentError model((x, (f1,)), ps, st)
        @test_throws ArgumentError model((x, (f1, f2, f2)), ps, st)
    end

    setups = [
        (;
            name = "1D, one input function",
            in_channels = 1, branch_channels = (2,), out_channels = 1,
            points = 9, branch_points = (7,), batches = 3, kwargs = (;),
        ),
        (;
            name = "2D, two input functions, heads and experts",
            in_channels = 2, branch_channels = (3, 1), out_channels = 2,
            points = 9, branch_points = (7, 5), batches = 2,
            kwargs = (; num_heads = 2, num_experts = 3),
        ),
        (;
            name = "3D with global parameters",
            in_channels = 5, branch_channels = (4, 3, 2), out_channels = 3,
            points = 6, branch_points = (6, 8, 1), batches = 1,
            kwargs = (; space_dim = 3, num_heads = 4, num_experts = 2, mlp_layers = 0),
        ),
    ]

    make_inputs(rng, T, setup) = (
        rand(rng, T, setup.points, setup.in_channels, setup.batches),
        map(
            (n, c) -> rand(rng, T, n, c, setup.batches),
            setup.branch_points, setup.branch_channels,
        ),
    )

    @testset "Forward pass: $(setup.name)" for setup in setups
        model = GNOT(
            setup.in_channels, setup.branch_channels, setup.out_channels;
            hidden_channels = 8, num_layers = 2, setup.kwargs...,
        )
        ps, st = Lux.setup(rng, model)
        inputs = make_inputs(rng, Float32, setup)

        y, st_new = @inferred model(inputs, ps, st)
        @test size(y) == (setup.points, setup.out_channels, setup.batches)
        @test eltype(y) == Float32
        @test all(isfinite, y)
        @test st_new == st

        @testset "Float64" begin
            ps64, st64 = Lux.f64((ps, st))
            y64, _ = model(Lux.f64(inputs), ps64, st64)
            @test eltype(y64) == Float64
            @test y64 ≈ y atol = 1.0f-4 rtol = 1.0f-4
        end
    end

    @testset "Linear attention: $nheads heads, $num_inputs inputs" for nheads in (1, 2, 4),
            num_inputs in (1, 3)

        layer = LinearAttention(8, num_inputs; nheads)
        ps, st = Lux.f64(Lux.setup(rng, layer))
        x = randn(rng, Float64, 8, 6, 2)
        ys = ntuple(i -> randn(rng, Float64, 8, 3 + i, 2), num_inputs)

        y, _ = layer((x, ys), ps, st)
        @test y ≈ linear_attention_reference(layer, (x, ys), ps) rtol = 1.0e-10

        # The attention weights sum to one, so constant values pass through unchanged.
        constant = randn(rng, Float64, 8)
        values = map(ps.values) do p
            return (; weight = zero(p.weight), bias = copy(constant))
        end
        proj = (; weight = [i == j ? 1.0 : 0.0 for i in 1:8, j in 1:8], bias = zeros(8))
        y_constant, _ = layer((x, ys), merge(ps, (; values, proj)), st)
        q = reshape(dense_reference(ps.query, x), 8 ÷ nheads, nheads, 6, 2)
        q_heads = reshape(mapslices(softmax_reference, q; dims = 1), 8, 6, 2)
        @test y_constant ≈ q_heads .+ num_inputs .* constant rtol = 1.0e-10
    end

    @testset "Point and batch structure" begin
        setup = setups[2]
        model = GNOT(
            setup.in_channels, setup.branch_channels, setup.out_channels;
            hidden_channels = 8, num_layers = 2, setup.kwargs...,
        )
        ps, st = Lux.f64(Lux.setup(rng, model))
        x, (f1, f2) = make_inputs(rng, Float64, setup)
        y, _ = model((x, (f1, f2)), ps, st)

        perm = [3, 1, 4, 9, 2, 8, 5, 7, 6]
        y_perm, _ = model((x[perm, :, :], (f1, f2)), ps, st)
        @test y_perm ≈ y[perm, :, :] rtol = 1.0e-10

        y_branch_perm, _ = model((x, (f1[[2, 7, 1, 4, 6, 3, 5], :, :], f2)), ps, st)
        @test y_branch_perm ≈ y rtol = 1.0e-10

        y_single, _ = model((x[:, :, 2:2], (f1[:, :, 2:2], f2[:, :, 2:2])), ps, st)
        @test y_single ≈ y[:, :, 2:2] rtol = 1.0e-10

        f2_modified = copy(f2)
        f2_modified[:, :, 1] .+= 1
        y_modified, _ = model((x, (f1, f2_modified)), ps, st)
        @test y_modified[:, :, 2] ≈ y[:, :, 2] rtol = 1.0e-10
        @test !(y_modified[:, :, 1] ≈ y[:, :, 1])
    end

    @testset "Mixture of experts" begin
        kwargs = (; hidden_channels = 8, num_layers = 2, num_heads = 2, space_dim = 2)
        single = GNOT(3, (2, 3), 2; kwargs..., num_experts = 1)
        multi = GNOT(3, (2, 3), 2; kwargs..., num_experts = 3)
        ps_single, st_single = Lux.f64(Lux.setup(rng, single))
        ps_multi, st_multi = Lux.f64(Lux.setup(rng, multi))

        inputs = (
            randn(rng, Float64, 7, 3, 2),
            (randn(rng, Float64, 5, 2, 2), randn(rng, Float64, 4, 3, 2)),
        )
        y_single, _ = single(inputs, ps_single, st_single)

        # The gate weights sum to one, so identical experts act as a single expert.
        y_shared, _ = multi(inputs, share_experts(ps_multi, ps_single), st_multi)
        @test y_shared ≈ y_single rtol = 1.0e-10

        # Distinct experts are mixed according to the gate.
        y_multi, _ = multi(inputs, ps_multi, st_multi)
        regated = map(ps_multi.blocks) do block
            layer_3 = (; block.gate.layer_3.weight, bias = block.gate.layer_3.bias .+ [3, 0, -3])
            return merge(block, (; gate = merge(block.gate, (; layer_3))))
        end
        y_regated, _ = multi(inputs, merge(ps_multi, (; blocks = regated)), st_multi)
        @test !(y_regated ≈ y_multi)

        # A single expert always has weight one.
        regated = map(ps_single.blocks) do block
            layer_3 = (; block.gate.layer_3.weight, bias = block.gate.layer_3.bias .+ 3)
            return merge(block, (; gate = merge(block.gate, (; layer_3))))
        end
        y_regated, _ = single(inputs, merge(ps_single, (; blocks = regated)), st_single)
        @test y_regated ≈ y_single rtol = 1.0e-10
    end

    @testset "Reactant compatibility" begin
        @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            model = GNOT(
                2, (3, 1), 1;
                hidden_channels = 4, num_layers = 1, num_heads = 2, num_experts = 2,
                mlp_ratio = 1, mlp_layers = 1,
            )
            ps, st = Lux.setup(rng, model)
            inputs = (
                rand(rng, Float32, 5, 2, 2),
                (rand(rng, Float32, 4, 3, 2), rand(rng, Float32, 3, 1, 2)),
            )
            ps_ra, st_ra = (ps, st) |> xdev
            inputs_ra = inputs |> xdev

            y, _ = model(inputs, ps, st)
            y_ra, _ = @jit model(inputs_ra, ps_ra, st_ra)
            @test y_ra |> cpu_device() ≈ y atol = 1.0f-3 rtol = 1.0f-3

            @testset "check gradients" begin
                ∂inputs_fd, ∂ps_fd = ∇sumabs2_finite_difference(model, inputs, ps, st)
                ∂inputs_ra, ∂ps_ra = ∇sumabs2_reactant(model, inputs_ra, ps_ra, st_ra)
                ∂inputs_ra, ∂ps_ra = (∂inputs_ra, ∂ps_ra) |> cpu_device()

                @test check_approx(∂inputs_fd, ∂inputs_ra; atol = 1.0f-2, rtol = 1.0f-2)
                @test check_approx(∂ps_fd, ∂ps_ra; atol = 1.0f-2, rtol = 1.0f-2)
            end
        end
    end
end
