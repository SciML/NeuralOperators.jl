using Lux, NeuralOperators, Random, Test

@testset "Representative public workflows" begin
    rng = Xoshiro(0)

    fno = FourierNeuralOperator(
        (2,), 2, 1, 2; num_layers = 1, positional_embedding = :grid
    )
    ps, st = Lux.setup(rng, fno)
    @test size(first(fno(rand(rng, Float32, 8, 1, 1), ps, st))) == (8, 1, 1)

    ffno = FactorizedFourierNeuralOperator(
        (2, 2), 1, 1, 4; num_layers = 1
    )
    ps, st = Lux.setup(rng, ffno)

    x = rand(rng, Float32, 8, 8, 1, 1)
    y, _ = ffno(x, ps, st)

    @test size(y) == (8, 8, 1, 1)
    @test all(isfinite, y)

    deeponet = DeepONet(; branch = (4, 3), trunk = (1, 3))
    ps, st = Lux.setup(rng, deeponet)
    @test size(
        first(
            deeponet(
                (rand(rng, Float32, 4, 2), rand(rng, Float32, 1, 5)), ps, st
            ),
        ),
    ) == (5, 2)

    nomad = NOMAD(; approximator = (4, 3), decoder = (4, 2))
    ps, st = Lux.setup(rng, nomad)
    @test size(
        first(
            nomad(
                (rand(rng, Float32, 4, 2), rand(rng, Float32, 1, 2)), ps, st
            ),
        ),
    ) == (2, 2)

    basis = laplace_beltrami_basis(reshape(0.0:7.0, 1, :), [1:7 2:8]', 2)
    norm = NORM(LaplaceBeltramiTransform(basis.basis; basis.mass); chs = (1, 2, 2, 2, 1))
    ps, st = Lux.setup(rng, norm)

    @test size(first(norm(rand(rng, Float32, 8, 1, 1), ps, st))) == (8, 1, 1)

    afno = AdaptiveFourierNeuralOperator(
        2, 1, 8; num_layers = 2, num_blocks = 4
    )
    ps, st = Lux.setup(rng, afno)

    x = rand(rng, Float32, 16, 16, 2, 3)
    y, _ = afno(x, ps, st)

    @test size(y) == (16, 16, 1, 3)
    @test all(isfinite, y)
end
