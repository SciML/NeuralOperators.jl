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

end
