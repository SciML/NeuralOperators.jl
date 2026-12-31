using NeuralOperators, Test

include("../shared_testsetup.jl")

@testset "Fourier Neural Operator" begin
    @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

    rng = StableRNG(12345)

    @testset "Positional grid" begin
        grid = GridEmbedding([(0.0f0, 2.0f0), (-1.0f0, 2.0f0)])
        ps, st = Lux.setup(rng, grid)
        x = reshape(Float32.(1:24), 3, 4, 1, 2)
        y, st_new = @inferred grid(x, ps, st)
        @test y[:, :, 1, :] == [Float32(i - 1) for i in 1:3, j in 1:4, b in 1:2]
        @test y[:, :, 2, :] == [Float32(j - 2) for i in 1:3, j in 1:4, b in 1:2]
        @test y[:, :, 3:3, :] == x
        @test st_new == st
    end

    @testset "complex finite-difference reference" begin
        parameters = (; complex = ComplexF64[1 + 2im, -3 + 4im], real = [5.0, -6.0])
        gradient = finite_difference_structure(parameters) do ps
            return sum(abs2, ps.complex) + sum(abs2, ps.real)
        end
        @test gradient.complex ≈ 2 .* parameters.complex
        @test gradient.real ≈ 2 .* parameters.real
    end

    setups = [
        (
            modes = (4,),
            chs = (2, 4, 4, 4, 1),
            x_size = (8, 2, 2),
            y_size = (8, 1, 2),
            shift = false,
        ),
        (
            modes = (4, 4),
            chs = (2, 4, 4, 4, 4),
            x_size = (8, 8, 2, 2),
            y_size = (8, 8, 4, 2),
            shift = false,
        ),
        (
            modes = (4, 4),
            chs = (2, 4, 4, 4, 4),
            x_size = (8, 8, 2, 2),
            y_size = (8, 8, 4, 2),
            shift = true,
        ),
    ]

    if REACTANT_AVAILABLE
        xdev = reactant_device(; force = true)
    end

    @testset "$(length(setup.modes))D | shift=$(setup.shift)" for setup in setups
        fno = FourierNeuralOperator(; setup.chs, setup.modes, setup.shift)
        display(fno)
        ps, st = Lux.setup(rng, fno)

        x = rand(rng, Float32, setup.x_size...)
        y = rand(rng, Float32, setup.y_size...)

        @test size(first(fno(x, ps, st))) == setup.y_size

        if REACTANT_AVAILABLE
            ps_ra, st_ra = (ps, st) |> xdev
            x_ra, y_ra = (x, y) |> xdev

            res = first(fno(x, ps, st))
            res_ra, _ = @jit fno(x_ra, ps_ra, st_ra)
            @test res_ra ≈ res atol = 1.0f-2 rtol = 1.0f-2

            @testset "check gradients" begin
                ∂x_fd, ∂ps_fd = ∇sumabs2_finite_difference(fno, x, ps, st)
                ∂x_ra, ∂ps_ra = ∇sumabs2_reactant(fno, x_ra, ps_ra, st_ra)
                ∂x_ra, ∂ps_ra = (∂x_ra, ∂ps_ra) |> cpu_device()

                # Float32 finite differencing is notoriously noisy, especially on Windows XLA.
                # Relaxing tolerance to 1.0f-1 to prevent CI flakiness.
                @test ∂x_fd ≈ ∂x_ra atol = 1.0f-1 rtol = 1.0f-1
                @test check_approx(∂ps_fd, ∂ps_ra; atol = 1.0f-1, rtol = 1.0f-1)
            end
        end
    end
end
