using NeuralOperators, Test

include("../shared_testsetup.jl")

@testset "NORM" begin
    @test REACTANT_AVAILABLE || Sys.WORD_SIZE == 32

    rng = StableRNG(12345)

    # Vertices of an octahedron: a closed surface embedded in three dimensions.
    points = Float64[1 -1 0 0 0 0; 0 0 1 -1 0 0; 0 0 0 0 1 -1]
    elements = [1 3 2 4 1 3 2 4; 3 2 4 1 3 2 4 1; 5 5 5 5 6 6 6 6]
    (; basis, mass) = laplace_beltrami_basis(points, elements, 4)

    setups = [
        (name = "least squares", mass = nothing, chs = (2, 4, 4, 4, 1), kwargs = (;)),
        (name = "mass weighted", mass = mass, chs = (1, 4, 4, 4, 4, 2), kwargs = (;)),
        (
            name = "channel MLP",
            mass = mass,
            chs = (2, 4, 4, 4, 1),
            kwargs = (; use_channel_mlp = true, fno_skip = :soft_gating),
        ),
    ]

    if REACTANT_AVAILABLE
        xdev = reactant_device(; force = true)
    end

    @testset "$(setup.name)" for setup in setups
        tform = LaplaceBeltramiTransform(basis; setup.mass)
        norm = NORM(tform; setup.chs, setup.kwargs...)
        display(norm)
        ps, st = Lux.setup(rng, norm)

        x_size = (size(basis, 1), first(setup.chs), 2)
        y_size = (size(basis, 1), last(setup.chs), 2)
        x = rand(rng, Float32, x_size...)

        @test size(first(norm(x, ps, st))) == y_size

        if REACTANT_AVAILABLE
            ps_ra, st_ra = (ps, st) |> xdev
            x_ra = x |> xdev

            res = first(norm(x, ps, st))
            res_ra, _ = @jit norm(x_ra, ps_ra, st_ra)
            @test res_ra ≈ res atol = 1.0f-2 rtol = 1.0f-2

            @testset "check gradients" begin
                ∂x_fd, ∂ps_fd = ∇sumabs2_finite_difference(norm, x, ps, st)
                ∂x_ra, ∂ps_ra = ∇sumabs2_reactant(norm, x_ra, ps_ra, st_ra)
                ∂x_ra, ∂ps_ra = (∂x_ra, ∂ps_ra) |> cpu_device()

                @test ∂x_fd ≈ ∂x_ra atol = 1.0f-2 rtol = 1.0f-2
                @test check_approx(∂ps_fd, ∂ps_ra; atol = 1.0f-2, rtol = 1.0f-2)
            end
        end
    end
end
