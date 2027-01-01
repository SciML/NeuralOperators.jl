using NeuralOperators, Test

include("../shared_testsetup.jl")

@testset "Factorized Fourier Neural Operator" begin
    @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

    rng = StableRNG(12345)

    setups = [
        (
            modes = (2,),
            x_size = (6, 2, 2),
            y_size = (6, 1, 2),
        ),
        (
            modes = (2, 3),
            x_size = (6, 8, 2, 2),
            y_size = (6, 8, 1, 2),
        ),
        (
            modes = (2, 2, 2),
            x_size = (4, 4, 4, 2, 2),
            y_size = (4, 4, 4, 1, 2),
        ),
    ]

    if REACTANT_AVAILABLE
        xdev = reactant_device(; force = true)
    end

    @testset "$(length(setup.modes))D" for setup in setups

        ffno = FactorizedFourierNeuralOperator(
            setup.modes, 2, 1, 4;
            num_layers = 2,
        )

        ps, st = Lux.setup(rng, ffno)

        x = rand(rng, Float32, setup.x_size...)

        res, _ = ffno(x, ps, st)

        @test size(res) == setup.y_size
        @test all(isfinite, res)

        if REACTANT_AVAILABLE
            ps_ra, st_ra = (ps, st) |> xdev
            x_ra = x |> xdev

            res_ra, _ = @jit ffno(x_ra, ps_ra, st_ra)

            @test res_ra ≈ res atol = 1.0f-2 rtol = 1.0f-2

            @testset "check gradients" begin

                ∂x_fd, ∂ps_fd =
                    ∇sumabs2_finite_difference(ffno, x, ps, st)

                ∂x_ra, ∂ps_ra =
                    ∇sumabs2_reactant(ffno, x_ra, ps_ra, st_ra)

                ∂x_ra, ∂ps_ra =
                    (∂x_ra, ∂ps_ra) |> cpu_device()

                @test ∂x_fd ≈ ∂x_ra atol = 1.0f-1 rtol = 1.0f-1

                @test check_approx(
                    ∂ps_fd, ∂ps_ra;
                    atol = 1.0f-1,
                    rtol = 1.0f-1,
                )
            end
        end
    end

    @testset "Complex-valued inputs" begin
        rng_complex = StableRNG(12345)

        ffno = NeuralOperators.FactorizedFourierNeuralOperator(
            (4, 4), 1, 1, 2;
            num_layers = 1
        )

        ps, st = Lux.setup(rng_complex, ffno)

        x = randn(rng_complex, ComplexF32, 4, 4, 1, 1)

        res, _ = ffno(x, ps, st)

        @test size(res) == (4, 4, 1, 1)
        @test eltype(res) == ComplexF32
        @test all(isfinite, res)

        if REACTANT_AVAILABLE
            xdev = reactant_device(; force = true)

            ps_ra, st_ra = (ps, st) |> xdev
            x_ra = x |> xdev

            res_ra, _ = @jit ffno(x_ra, ps_ra, st_ra)
            res_ra = res_ra |> cpu_device()

            @test eltype(res_ra) == ComplexF32
            @test all(isfinite, res_ra)
            @test res_ra ≈ res atol = 1.0f-2 rtol = 1.0f-2

            @testset "check gradients" begin
                ∂x_fd, ∂ps_fd =
                    ∇sumabs2_finite_difference(ffno, x, ps, st)

                ∂x_ra, ∂ps_ra =
                    ∇sumabs2_reactant(ffno, x_ra, ps_ra, st_ra)

                ∂x_ra, ∂ps_ra =
                    (∂x_ra, ∂ps_ra) |> cpu_device()

                @test all(isfinite, ∂x_ra)
                @test ∂x_fd ≈ ∂x_ra atol = 1.0f-1 rtol = 1.0f-1

                @test check_approx(
                    ∂ps_fd, ∂ps_ra;
                    atol = 1.0f-1,
                    rtol = 1.0f-1,
                )
            end
        end

        @testset "Mode bounds" begin
            layer = NeuralOperators.FactorizedSpectralConv(
                1 => 1, (4, 4)
            )

            ps_s, st_s = Lux.setup(rng_complex, layer)

            y, _ = layer(x, ps_s, st_s)

            @test size(y) == size(x)
            @test eltype(y) == ComplexF32

            @test_throws ArgumentError layer(real.(x), ps_s, st_s)
        end
    end

    @testset "Spectral axis correctness" begin

        @testset "1D" begin
            layer = NeuralOperators.FactorizedSpectralConv(
                1 => 1, (1,)
            )

            ps, st = Lux.setup(rng, layer)

            x = reshape(Float32[2, 4, 6, 8], 4, 1, 1)

            ps.convs[1].weight .= 1

            y, _ = layer(x, ps, st)

            expected = reshape(Float32[5, 5, 5, 5], 4, 1, 1)

            @test y ≈ expected
        end

        @testset "2D" begin
            layer = NeuralOperators.FactorizedSpectralConv(
                1 => 1, (1, 1)
            )

            ps, st = Lux.setup(rng, layer)

            x = reshape(
                Float32[
                    2 4 6;
                    8 10 12
                ],
                2, 3, 1, 1
            )

            # Retain only the contribution from the first axis.
            ps.convs[1].weight .= 1
            ps.convs[2].weight .= 0

            y, _ = layer(x, ps, st)

            expected = reshape(
                Float32[
                    5 7 9;
                    5 7 9
                ],
                2, 3, 1, 1
            )

            @test y ≈ expected

            # Retain only the contribution from the second axis.
            ps.convs[1].weight .= 0
            ps.convs[2].weight .= 1

            y, _ = layer(x, ps, st)

            expected = reshape(
                Float32[
                    4 4 4;
                    10 10 10
                ],
                2, 3, 1, 1
            )

            @test y ≈ expected
        end


        @testset "3D" begin
            layer = NeuralOperators.FactorizedSpectralConv(
                1 => 1, (1, 1, 1)
            )

            ps, st = Lux.setup(rng, layer)

            x = reshape(
                Float32[
                    2i + 4j + 8k
                        for i in 1:2, j in 1:3, k in 1:4
                ],
                2, 3, 4, 1, 1
            )

            # Retain only the first axis contribution.
            ps.convs[1].weight .= 1
            ps.convs[2].weight .= 0
            ps.convs[3].weight .= 0

            y, _ = layer(x, ps, st)

            expected = reshape(
                Float32[
                    3 + 4j + 8k
                        for i in 1:2, j in 1:3, k in 1:4
                ],
                2, 3, 4, 1, 1
            )

            @test y ≈ expected

            # Retain only the second axis contribution.
            ps.convs[1].weight .= 0
            ps.convs[2].weight .= 1
            ps.convs[3].weight .= 0

            y, _ = layer(x, ps, st)

            expected = reshape(
                Float32[
                    2i + 8 + 8k
                        for i in 1:2, j in 1:3, k in 1:4
                ],
                2, 3, 4, 1, 1
            )

            @test y ≈ expected

            # Retain only the third axis contribution.
            ps.convs[1].weight .= 0
            ps.convs[2].weight .= 0
            ps.convs[3].weight .= 1

            y, _ = layer(x, ps, st)

            expected = reshape(
                Float32[
                    2i + 4j + 20
                        for i in 1:2, j in 1:3, k in 1:4
                ],
                2, 3, 4, 1, 1
            )

            @test y ≈ expected
        end
    end

    @testset "Fourier mode validation" begin
        x = rand(rng, Float32, 6, 8, 1, 1)

        # Invalid modes along the first spatial axis.
        layer = NeuralOperators.FactorizedSpectralConv(
            1 => 1, (5, 3)
        )

        ps, st = Lux.setup(rng, layer)

        @test_throws ArgumentError layer(x, ps, st)

        # Invalid modes along the second spatial axis.
        layer = NeuralOperators.FactorizedSpectralConv(
            1 => 1, (3, 6)
        )

        ps, st = Lux.setup(rng, layer)

        @test_throws ArgumentError layer(x, ps, st)

        # Maximum valid modes along both spatial axes.
        layer = NeuralOperators.FactorizedSpectralConv(
            1 => 1, (4, 5)
        )

        ps, st = Lux.setup(rng, layer)

        y, _ = layer(x, ps, st)

        @test size(y) == size(x)
    end

    @testset "Invalid configurations" begin

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (), 2, 1, 4
        )

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (2, 2, 2, 2), 2, 1, 4
        )

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (0,), 2, 1, 4
        )

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (2,), 0, 1, 4
        )

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (2,), 2, 1, 4; num_layers = 0
        )

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (2,), 2, 1, 4; expansion = 0
        )
    end
end
