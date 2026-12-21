using NeuralOperators, Test
using NeuralOperators: AFNOSpectralMixing, AFNOBlock, softshrink, rfft, irfft

include("../shared_testsetup.jl")

function afno_reference(x, ps, B, λ)
    spatial_dims = 1:(ndims(x) - 2)
    spatial_size = size(x)[1:(end - 2)]
    scale = sqrt(Float32(prod(spatial_size)))

    z = rfft(x, spatial_dims) ./ scale
    y_fft = zero.(z)

    C = size(x, ndims(x) - 1)
    N = size(x, ndims(x))
    D = C ÷ B

    freq_size = size(z)[1:(end - 2)]

    for b in 1:B
        channels = ((b - 1) * D + 1):(b * D)

        W1 = complex.(ps.Wr1[:, :, b], ps.Wi1[:, :, b])
        W2 = complex.(ps.Wr2[:, :, b], ps.Wi2[:, :, b])

        b1 = complex.(ps.br1[:, 1, b], ps.bi1[:, 1, b])
        b2 = complex.(ps.br2[:, 1, b], ps.bi2[:, 1, b])

        for n in 1:N
            for I in CartesianIndices(freq_size)
                indices = Tuple(I)

                v = z[indices..., channels, n]

                h = W1 * v + b1

                h = complex.(
                    max.(real.(h), 0.0f0),
                    max.(imag.(h), 0.0f0)
                )

                q = W2 * h + b2

                qr = sign.(real.(q)) .*
                    max.(abs.(real.(q)) .- λ, 0.0f0)

                qi = sign.(imag.(q)) .*
                    max.(abs.(imag.(q)) .- λ, 0.0f0)

                y_fft[indices..., channels, n] .= complex.(qr, qi)
            end
        end
    end

    y = irfft(y_fft, size(x, 1), spatial_dims) .* scale

    return x .+ y
end

@testset "Adaptive Fourier Neural Operator" begin
    rng = StableRNG(12345)

    @testset "Constructor validation" begin
        @test_throws ArgumentError AFNOSpectralMixing(0, 2, 2, 0.01f0)
        @test_throws ArgumentError AFNOSpectralMixing(8, 0, 2, 0.01f0)
        @test_throws ArgumentError AFNOSpectralMixing(8, 3, 2, 0.01f0)
        @test_throws ArgumentError AFNOSpectralMixing(8, 2, 0, 0.01f0)
        @test_throws ArgumentError AFNOSpectralMixing(8, 2, 2, -0.01f0)
        @test_throws ArgumentError AFNOSpectralMixing(8, 2, 2, Inf32)
        @test_throws ArgumentError AFNOSpectralMixing(8, 2, 2, NaN32)

        @test_throws ArgumentError AFNOBlock(8; mlp_ratio = 0)

        @test_throws ArgumentError AdaptiveFourierNeuralOperator(0, 1, 8)
        @test_throws ArgumentError AdaptiveFourierNeuralOperator(2, 0, 8)
        @test_throws ArgumentError AdaptiveFourierNeuralOperator(2, 1, 0)
        @test_throws ArgumentError AdaptiveFourierNeuralOperator(2, 1, 8; num_layers = 0)
    end

    @testset "Input validation" begin
        layer = AFNOSpectralMixing(8, 2, 2, 0.01f0)
        ps, st = Lux.setup(rng, layer)

        @test_throws ArgumentError layer(
            rand(rng, Float32, 8, 2), ps, st
        )

        @test_throws ArgumentError layer(
            rand(rng, Float32, 8, 4, 2), ps, st
        )
    end

    @testset "Forward pass" begin
        setups = [
            (
                x_size = (7, 2, 2),
                y_size = (7, 1, 2),
            ),
            (
                x_size = (8, 5, 2, 2),
                y_size = (8, 5, 1, 2),
            ),
            (
                x_size = (5, 4, 7, 2, 2),
                y_size = (5, 4, 7, 1, 2),
            ),
        ]

        model = AdaptiveFourierNeuralOperator(
            2, 1, 8;
            num_layers = 2,
            num_blocks = 4,
        )

        ps, st = Lux.setup(rng, model)

        @testset "$(length(setup.x_size) - 2)D" for setup in setups
            x = rand(rng, Float32, setup.x_size...)
            y, _ = model(x, ps, st)

            @test size(y) == setup.y_size
            @test all(isfinite, y)
        end
    end

    @testset "Parameter count" begin
        C = 8
        r = 2

        @testset "$B blocks" for B in (1, 4, 8)
            layer = AFNOSpectralMixing(C, B, r, 0.01f0)
            ps, _ = Lux.setup(rng, layer)

            expected = 4 * r * C^2 ÷ B + 2 * C * (r + 1)

            @test Lux.parameterlength(layer) == expected
            @test sum(length, values(ps)) == expected
        end
    end

    @testset "Spectral residual identity" begin
        layer = AFNOSpectralMixing(8, 4, 2, 0.01f0)
        ps, st = Lux.setup(rng, layer)

        ps_zero = map(p -> zero.(p), ps)

        setups = [
            (7, 8, 2),
            (8, 5, 8, 2),
            (5, 4, 7, 8, 2),
        ]

        @testset "$(length(x_size) - 2)D" for x_size in setups
            x = randn(rng, Float32, x_size...)
            y, _ = layer(x, ps_zero, st)

            @test y ≈ x
        end
    end

    @testset "Block independence" begin
        layer = AFNOSpectralMixing(8, 4, 2, 0.0f0)
        ps, st = Lux.setup(rng, layer)

        x = randn(rng, Float32, 7, 8, 2)

        x_modified = copy(x)
        x_modified[:, 1:2, :] .+= 2.0f0

        y, _ = layer(x, ps, st)
        y_modified, _ = layer(x_modified, ps, st)

        @test y[:, 3:8, :] ≈ y_modified[:, 3:8, :]
        @test !(y[:, 1:2, :] ≈ y_modified[:, 1:2, :])
        @test !((y[:, 1:2, :] .- x[:, 1:2, :]) ≈ (y_modified[:, 1:2, :] .- x_modified[:, 1:2, :]))

    end

    @testset "Soft-thresholding" begin
        x = Float32[-2, -0.5, -0.2, 0, 0.2, 0.5, 2]

        expected = Float32[-1.5, 0, 0, 0, 0, 0, 1.5]

        @test softshrink.(x, 0.5f0) ≈ expected
        @test softshrink.(x, 0.0f0) ≈ x
    end

    @testset "Numerical correctness" begin
        B = 2
        λ = 0.05f0

        layer = AFNOSpectralMixing(4, B, 2, λ)
        ps, st = Lux.setup(rng, layer)

        ps = map(
            p -> 0.5f0 .* randn(rng, Float32, size(p)...),
            ps
        )

        setups = [
            (7, 4, 2),
            (5, 6, 4, 2),
            (5, 4, 3, 4, 2),
        ]

        @testset "$(length(x_size) - 2)D" for x_size in setups
            x = randn(rng, Float32, x_size...)

            y, _ = layer(x, ps, st)
            y_ref = afno_reference(x, ps, B, λ)

            @test y ≈ y_ref atol = 1.0f-5 rtol = 1.0f-5

            @test !(y ≈ x)
        end

        x = randn(rng, Float32, 7, 4, 2)

        y, _ = layer(x, ps, st)
        y_single, _ = layer(x[:, :, 1:1], ps, st)

        @test y[:, :, 1:1] ≈ y_single
    end

    @testset "Reactant compatibility" begin
        @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            model = AdaptiveFourierNeuralOperator(
                2, 1, 4;
                num_layers = 2,
                num_blocks = 2,
                expansion = 2,
                mlp_ratio = 2,
                sparsity_threshold = 0.0f0,
            )

            ps, st = Lux.setup(rng, model)
            ps_ra, st_ra = (ps, st) |> xdev

            setups = [
                (7, 2, 2),
                (5, 6, 2, 2),
                (5, 4, 3, 2, 2),
            ]

            @testset "$(length(x_size) - 2)D" for x_size in setups
                x = randn(rng, Float32, x_size...)
                x_ra = x |> xdev

                y, _ = model(x, ps, st)
                y_ra, _ = @jit model(x_ra, ps_ra, st_ra)

                @test y_ra |> cpu_device() ≈ y atol = 1.0f-2 rtol = 1.0f-2

                @testset "check gradients" begin
                    dx_fd, dps_fd = ∇sumabs2_finite_difference(
                        model, x, ps, st
                    )

                    dx_ra, dps_ra = ∇sumabs2_reactant(
                        model, x_ra, ps_ra, st_ra
                    )

                    dx_ra, dps_ra = (dx_ra, dps_ra) |> cpu_device()

                    @test dx_fd ≈ dx_ra atol = 1.0f-1 rtol = 1.0f-1

                    @test check_approx(
                        dps_fd, dps_ra;
                        atol = 1.0f-1,
                        rtol = 1.0f-1,
                    )
                end
            end
        end
    end
    @testset "Zero sparsity threshold gradient" begin
        rng = StableRNG(12345)

        layer = NeuralOperators.AFNOSpectralMixing(2, 1, 1, 0.0f0)

        ps, st = Lux.setup(rng, layer)
        ps = map(p -> zero.(p), ps)

        x = ones(Float32, 4, 2, 1)

        y, _ = layer(x, ps, st)
        @test y ≈ x

        h = 0.01f0

        ps_plus = deepcopy(ps)
        ps_minus = deepcopy(ps)

        ps_plus.br2[1, 1, 1] += h
        ps_minus.br2[1, 1, 1] -= h

        loss_plus = sum(abs2, first(layer(x, ps_plus, st)))
        loss_minus = sum(abs2, first(layer(x, ps_minus, st)))

        grad_fd = (loss_plus - loss_minus) / (2 * h)

        @test abs(grad_fd) > 1.0f-2

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            x_ra = x |> xdev
            ps_ra, st_ra = (ps, st) |> xdev

            _, dps_ra = ∇sumabs2_reactant(
                layer, x_ra, ps_ra, st_ra
            )

            grad_ra = cpu_device()(dps_ra).br2[1, 1, 1]

            @test isapprox(
                grad_fd, grad_ra;
                atol = 1.0f-3, rtol = 1.0f-2
            )
        end
    end

    @testset "Float16 FFT normalization" begin
        rng = StableRNG(12345)

        model = AdaptiveFourierNeuralOperator(
            2, 1, 4;
            num_layers = 1,
            num_blocks = 2
        )

        ps, st = Lux.setup(rng, model)

        for spatial_shape in ((7, 6), (256, 256))
            x = rand(rng, Float32, spatial_shape..., 2, 1)

            x16, ps16, st16 = Lux.f16((x, ps, st))

            y, _ = model(x16, ps16, st16)

            @test size(y) == (spatial_shape..., 1, 1)
            @test all(isfinite, y)
        end
    end

    @testset "Higher-dimensional spatial inputs" begin
        rng = StableRNG(12345)

        model = AdaptiveFourierNeuralOperator(
            2, 1, 4;
            num_layers = 1,
            num_blocks = 2
        )

        ps, st = Lux.setup(rng, model)

        for rank in (4, 5)
            spatial_shape = ntuple(_ -> 4, rank)

            x = randn(rng, Float32, spatial_shape..., 2, 1)

            y, _ = model(x, ps, st)

            @test size(y) == (spatial_shape..., 1, 1)
            @test all(isfinite, y)
        end
    end
    @testset "Channel-wise LayerNorm" begin

        rng = StableRNG(12345)

        block = NeuralOperators.AFNOBlock(4; num_blocks = 2)

        ps, st = Lux.setup(rng, block)

        x = reshape(Float32.(1:32), 2, 2, 4, 2)

        for name in (:norm1, :norm2)
            norm = getproperty(block, name)
            norm_ps = getproperty(ps, name)
            norm_st = getproperty(st, name)

            for dims in ((7,), (3, 5), (3, 5, 7), (2, 3, 4, 5), (2, 3, 4, 5, 6))
                x_rank = randn(rng, Float32, dims..., 4, 2)

                y_rank, _ = NeuralOperators.apply_channelwise(
                    x_rank, norm, norm_ps, norm_st
                )

                y_ref = similar(x_rank)

                for I in CartesianIndices(dims), b in 1:2
                    v = reshape(x_rank[Tuple(I)..., :, b], 4, 1)

                    v_norm, _ = norm(v, norm_ps, norm_st)

                    y_ref[Tuple(I)..., :, b] .= vec(v_norm)
                end

                @test size(y_rank) == size(x_rank)
                @test isapprox(y_rank, y_ref; atol = 1.0f-5, rtol = 1.0f-5)
            end

            y, _ = NeuralOperators.apply_channelwise(
                x, norm, norm_ps, norm_st
            )

            @test size(y) == size(x)

            x_spatial = copy(x)
            x_spatial[2, 2, :, 1] .+= 100.0f0

            y_spatial, _ = NeuralOperators.apply_channelwise(
                x_spatial, norm, norm_ps, norm_st
            )

            @test isapprox(
                y[1, 1, :, 1],
                y_spatial[1, 1, :, 1]
            )

            x_batch = copy(x)
            x_batch[:, :, :, 2] .+= 100.0f0

            y_batch, _ = NeuralOperators.apply_channelwise(
                x_batch, norm, norm_ps, norm_st
            )

            @test isapprox(
                y[:, :, :, 1],
                y_batch[:, :, :, 1]
            )

            @test all(
                v -> abs(v) < 1.0f-5,
                sum(y; dims = 3) ./ 4
            )

            @test isapprox(
                sum(abs2, y; dims = 3) ./ 4,
                ones(Float32, 2, 2, 1, 2);
                atol = 1.0f-5,
                rtol = 1.0f-5
            )
        end
    end

    @testset "Spectral activity at initialization" begin
        rng = StableRNG(12345)

        layer = NeuralOperators.AFNOSpectralMixing(
            8, 4, 2, 0.01f0
        )

        ps, st = Lux.setup(rng, layer)

        x = randn(rng, Float32, 16, 16, 8, 2)
        y, _ = layer(x, ps, st)

        @test all(isfinite, y)
        @test maximum(abs, y .- x) > 1.0f-5
    end
    @testset "Soft-thresholding precision preservation" begin
        for T in (Float16, Float32, Float64)
            for λ in (0.25f0, 0.25, 0.0f0)
                x = T(1.5)
                y = softshrink(x, λ)

                @test typeof(y) === T
                @test y ≈ T(1.5 - λ)
            end
        end
    end

    @testset "Spectral parameter gradients at initialization" begin
        rng = StableRNG(12345)

        layer = AFNOSpectralMixing(8, 4, 2, 0.01f0)

        ps, st = Lux.setup(rng, layer)

        x = randn(rng, Float32, 16, 16, 8, 2)
        y, _ = layer(x, ps, st)

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            x_ra = x |> xdev
            ps_ra, st_ra = (ps, st) |> xdev

            y_ra, _ = @jit layer(x_ra, ps_ra, st_ra)

            @test isapprox(
                cpu_device()(y_ra), y;
                atol = 1.0f-2,
                rtol = 1.0f-2
            )

            dx_ra, dps_ra = ∇sumabs2_reactant(
                layer, x_ra, ps_ra, st_ra
            )

            dx, dps = (dx_ra, dps_ra) |> cpu_device()

            @test all(isfinite, dx)

            for name in (:Wr1, :Wi1, :Wr2, :Wi2)
                grad = getproperty(dps, name)

                @test all(isfinite, grad)
                @test any(!iszero, grad)
            end

            for name in (:br1, :bi1, :br2, :bi2)
                grad = getproperty(dps, name)

                @test all(isfinite, grad)
            end
        end
    end

    @testset "Float16 FFT coefficient overflow" begin
        rng = StableRNG(12345)

        layer = AFNOSpectralMixing(4, 2, 1, 0.0f0)

        ps, st = Lux.setup(rng, layer)

        ps = map(p -> zero.(p), ps)

        # Identity mappings in both spectral layers
        for b in 1:2
            for d in 1:2
                ps.Wr1[d, d, b] = 1.0f0
                ps.Wr2[d, d, b] = 1.0f0
            end
        end

        ps16, st16 = Lux.f16((ps, st))

        x = ones(Float16, 256, 256, 4, 1)

        y, _ = layer(x, ps16, st16)

        @test size(y) == size(x)
        @test eltype(y) === Float16
        @test all(isfinite, y)

        # Identity spectral mapping + residual connection
        @test isapprox(
            y, Float16(2) .* x;
            atol = 1.0f-3,
            rtol = 1.0f-3
        )

        @testset "Reactant Float16 compatibility" begin
            if REACTANT_AVAILABLE
                xdev = reactant_device(; force = true)

                x_ra = x |> xdev
                ps_ra, st_ra = (ps16, st16) |> xdev

                y_ra, _ = @jit layer(x_ra, ps_ra, st_ra)

                y_cpu = cpu_device()(y_ra)

                @test size(y_cpu) == size(x)
                @test eltype(y_cpu) === Float16
                @test all(isfinite, y_cpu)

                @test isapprox(
                    y_cpu, y;
                    atol = 1.0f-3,
                    rtol = 1.0f-3
                )
            end
        end
    end

    @testset "Mixed-precision spectral correctness" begin
        rng = StableRNG(12345)

        layer = AFNOSpectralMixing(8, 4, 2, 0.01f0)

        ps, st = Lux.setup(rng, layer)

        ps16, st16 = Lux.f16((ps, st))

        x16 = Float16.(randn(rng, Float32, 8, 8, 8, 2))

        # Reference using promoted half-precision inputs
        # and parameters
        x32 = Float32.(x16)
        ps32 = map(p -> Float32.(p), ps16)

        y_ref, _ = layer(x32, ps32, st16)
        y_ref = Float16.(y_ref)

        y, _ = layer(x16, ps16, st16)

        @test size(y) == size(x16)
        @test eltype(y) === Float16
        @test all(isfinite, y)

        @test isapprox(
            y, y_ref;
            atol = 1.0f-3,
            rtol = 1.0f-3
        )

        @testset "Reactant mixed precision" begin
            if REACTANT_AVAILABLE
                xdev = reactant_device(; force = true)

                x_ra = x16 |> xdev
                ps_ra, st_ra = (ps16, st16) |> xdev

                y_ra, _ = @jit layer(x_ra, ps_ra, st_ra)

                y_cpu = cpu_device()(y_ra)

                @test size(y_cpu) == size(x16)
                @test eltype(y_cpu) === Float16
                @test all(isfinite, y_cpu)

                @test isapprox(
                    y_cpu, y_ref;
                    atol = 1.0f-2,
                    rtol = 1.0f-2
                )
            end
        end
    end

    @testset "Float64 precision preservation" begin
        rng = StableRNG(12345)

        layer = AFNOSpectralMixing(4, 2, 2, 0.01f0)

        ps, st = Lux.setup(rng, layer)

        ps64, st64 = Lux.f64((ps, st))

        x = randn(rng, Float64, 4, 4, 4, 2)

        y, _ = layer(x, ps64, st64)

        y_ref = afno_reference(x, ps64, 2, 0.01f0)

        @test eltype(y) === Float64
        @test size(y) == size(x)
        @test all(isfinite, y)

        @test isapprox(
            y, y_ref;
            atol = 1.0e-10,
            rtol = 1.0e-10
        )
    end

    @testset "Float16 spectral gradients" begin
        if REACTANT_AVAILABLE
            rng = StableRNG(12345)

            layer = AFNOSpectralMixing(8, 4, 2, 0.01f0)

            ps, st = Lux.setup(rng, layer)
            ps16, st16 = Lux.f16((ps, st))

            x16 = Float16.(randn(rng, Float32, 8, 8, 8, 2))

            xdev = reactant_device(; force = true)

            x_ra = x16 |> xdev
            ps_ra, st_ra = (ps16, st16) |> xdev

            dx_ra, dps_ra = ∇sumabs2_reactant(
                layer, x_ra, ps_ra, st_ra
            )

            dx, dps = (dx_ra, dps_ra) |> cpu_device()

            @test size(dx) == size(x16)
            @test all(isfinite, dx)

            for name in keys(dps)
                grad = getproperty(dps, name)
                param = getproperty(ps16, name)

                @test size(grad) == size(param)
                @test all(isfinite, grad)
            end

            for name in (:Wr1, :Wi1, :Wr2, :Wi2)
                @test any(!iszero, getproperty(dps, name))
            end
        end
    end

    @testset "Integer input compatibility" begin
        block = AFNOBlock(4; num_blocks = 2)
        ps, st = Lux.setup(rng, block)

        x = rand(rng, 1:10, 16, 4, 1)

        y, _ = block(x, ps, st)
        y_float, _ = block(Float32.(x), ps, st)

        @test size(y) == size(x)
        @test eltype(y) == Float32
        @test all(isfinite, y)
        @test y ≈ y_float
    end


end
