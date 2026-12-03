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

    @testset "Invalid configurations" begin

        @test_throws AssertionError FactorizedFourierNeuralOperator(
            (), 2, 1, 4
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
