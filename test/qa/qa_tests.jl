using JET, NeuralOperators, SciMLTesting, Test

run_qa(NeuralOperators)

@testset "Positional grid inference" begin
    layer = GridEmbedding([(0.0f0, 1.0f0), (0.0f0, 1.0f0)])
    x = zeros(Float32, 3, 4, 1, 2)
    JET.@test_opt target_modules = (NeuralOperators,) layer(x, (;), (;))
end
