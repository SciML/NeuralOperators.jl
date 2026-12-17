using LinearAlgebra, Lux, NeuralOperators, Random, SparseArrays, Test
import NeuralOperators: inverse, transform, truncate_modes

# Structured simplicial meshes of the unit interval, square, and cube.
function unit_cube_mesh(cells::Integer, dimension::Integer)
    nodes_per_axis = cells + 1
    grid = CartesianIndices(ntuple(Returns(nodes_per_axis), dimension))
    node_index = LinearIndices(grid)
    points = [(index[axis] - 1) / cells for axis in 1:dimension, index in vec(grid)]

    # Kuhn triangulation: one simplex per ordering of the coordinate axes.
    orderings = dimension == 1 ? [[1]] :
        dimension == 2 ? [[1, 2], [2, 1]] :
        [[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1]]
    elements = Vector{Int}[]
    for corner in CartesianIndices(ntuple(Returns(cells), dimension)), ordering in orderings
        vertex = collect(Tuple(corner))
        simplex = [node_index[vertex...]]
        for axis in ordering
            vertex[axis] += 1
            push!(simplex, node_index[vertex...])
        end
        push!(elements, simplex)
    end
    return points, reduce(hcat, elements)
end

@testset "Mesh eigenfunctions" begin
    @testset "unit cube in $(dimension)D" for (dimension, cells) in ((1, 200), (2, 24), (3, 8))
        points, elements = unit_cube_mesh(cells, dimension)
        modes = 2 * dimension + 2
        (; eigenvalues, basis, mass) = laplace_beltrami_basis(points, elements, modes)

        # Neumann eigenvalues of the unit cube are π² times sums of squared integers.
        squares = sort!(
            vec([sum(abs2, k) for k in Iterators.product(ntuple(Returns(0:3), dimension)...)])
        )
        @test eigenvalues ./ π^2 ≈ squares[1:modes] atol = 0.1
        @test sum(mass) ≈ 1
        @test size(basis) == (size(points, 2), modes)
        @test basis' * Diagonal(mass) * basis ≈ I
        @test all(≈(first(basis)), basis[:, 1])
    end

    @testset "closed curve embedded in the plane" begin
        nodes = 400
        angles = range(0, 2π; length = nodes + 1)[1:nodes]
        points = permutedims([cos.(angles) sin.(angles)])
        elements = permutedims([1:nodes mod1.(2:(nodes + 1), nodes)])
        (; eigenvalues, mass) = laplace_beltrami_basis(points, elements, 7)

        @test eigenvalues ≈ [0, 1, 1, 4, 4, 9, 9] atol = 1.0e-2
        @test sum(mass) ≈ 2π rtol = 1.0e-4
    end

    @testset "geometry is evaluated in Float64" begin
        elements = [1; 2; 3;;]

        # The Gram matrix of this slender triangle is singular in `Float32`.
        slender = Float32[0 1 1; 0 0 1.0f-4]
        reference = laplace_beltrami_basis(Float64.(slender), elements, 2)
        result = laplace_beltrami_basis(slender, elements, 2)
        @test sum(result.mass) ≈ 5.0e-5 rtol = 1.0e-5
        @test result.mass ≈ reference.mass

        # Squared integer coordinates would overflow `Int32`.
        large = Int32[0 50000 0; 0 0 50000]
        result = laplace_beltrami_basis(large, elements, 3)
        @test sum(result.mass) ≈ 1.25e9
        @test all(≥(-1.0e-12), result.eigenvalues)
        @test result.eigenvalues[2] > 0

        # Translated integer coordinates are subtracted exactly.
        segment = laplace_beltrami_basis(reshape(Int64[2^53, 2^53 + 1], 1, :), [1; 2;;], 2)
        @test segment.mass ≈ [0.5, 0.5]
        @test segment.eigenvalues ≈ [0, 4] atol = 1.0e-12

        # So are unsigned and rational coordinates.
        for (points, elements) in (
                (UInt32[0 1], [1; 2;;]),
                (UInt32[0 1], [2; 1;;]),
                (reshape(Rational{Int64}[2^53, 2^53 + 1], 1, :), [1; 2;;]),
            )
            segment = laplace_beltrami_basis(points, elements, 2)
            @test segment.mass ≈ [0.5, 0.5]
            @test segment.eigenvalues ≈ [0, 4] atol = 1.0e-12
        end
    end

    @testset "nearly degenerate elements are rejected" begin
        thin = [0.0 1.0 1.0; 0.0 0.0 1.0e-8]
        for vertex_order in ([1, 2, 3], [2, 1, 3], [3, 1, 2])
            @test_throws ArgumentError laplace_beltrami_basis(thin, reshape(vertex_order, :, 1), 3)
        end
        @test_throws ArgumentError laplace_beltrami_basis([0.0 1.0 1.0], [1 2; 2 3], 2)
    end

    @testset "unreferenced nodes are rejected" begin
        @test_throws ArgumentError laplace_beltrami_basis([0.0 0.5 1.0], [1; 2;;], 1)
    end
end

@testset "Laplace–Beltrami transform" begin
    rng = Xoshiro(0)
    points, elements = unit_cube_mesh(8, 2)
    (; basis, mass) = laplace_beltrami_basis(points, elements, 6)
    nodes, modes = size(basis)

    @testset "interface" begin
        tform = LaplaceBeltramiTransform(basis; mass)
        @test tform isa NeuralOperators.AbstractTransform{Float32}
        @test ndims(tform) == 1
        @test sprint(show, tform) == "LaplaceBeltramiTransform{Float32}(nodes=81, modes=6)"
        @test eltype(LaplaceBeltramiTransform{Float64}(basis; mass)) === Float64
        @test_throws MethodError LaplaceBeltramiTransform{Float16}(basis)

        x = rand(rng, Float32, nodes, 3, 2)
        coefficients = transform(tform, x)
        @test size(coefficients) == (modes, 3, 2)
        @test truncate_modes(tform, coefficients) === coefficients
        @test size(inverse(tform, coefficients, x)) == size(x)

        @test_throws DimensionMismatch LaplaceBeltramiTransform(basis, basis)

        # Matching modes but a different number of nodes is not a map between the same
        # manifold either.
        @test_throws DimensionMismatch LaplaceBeltramiTransform(
            ones(Float32, 8, 2), ones(Float32, 2, 7)
        )
    end

    @testset "projection | mass=$(name)" for (name, weights) in (
            ("none", nothing),
            ("lumped", mass),
            ("matrix", Diagonal(mass) + 1.0e-3 * (ones(nodes, nodes) + I)),
        )
        tform = LaplaceBeltramiTransform{Float64}(basis; mass = weights)
        coefficients = rand(rng, modes, 2, 3)
        x = inverse(tform, coefficients, coefficients)

        # Functions in the span of the basis are reproduced exactly.
        @test transform(tform, x) ≈ coefficients
        @test inverse(tform, transform(tform, x), x) ≈ x
    end

    @testset "mass weighting gives the L² projection" begin
        tform = LaplaceBeltramiTransform{Float64}(basis; mass)
        @test tform.projection ≈ basis' * Diagonal(mass)

        # The residual of the projection is orthogonal to the basis in the mass inner
        # product, also for a basis that is not orthonormal.
        skewed = basis * (I + rand(rng, modes, modes) / 2)
        tform = LaplaceBeltramiTransform{Float64}(skewed; mass)
        x = rand(rng, nodes, 1, 1)
        residual = x - inverse(tform, transform(tform, x), x)
        @test norm(skewed' * (mass .* vec(residual))) < 1.0e-10

        # The same holds for a mass matrix that is not diagonal.
        full_mass = Diagonal(mass) + 1.0e-3 * (ones(nodes, nodes) + I)
        tform = LaplaceBeltramiTransform{Float64}(skewed; mass = full_mass)
        residual = x - inverse(tform, transform(tform, x), x)
        @test norm(skewed' * (full_mass * vec(residual))) < 1.0e-10

        # Sparse mass matrices give the same projection.
        sparse_tform = LaplaceBeltramiTransform{Float64}(skewed; mass = sparse(full_mass))
        @test sparse_tform.projection ≈ tform.projection
    end

    @testset "nearly dependent Float32 basis" begin
        # The Gram matrix of this full-rank basis is singular in `Float32`.
        tform = LaplaceBeltramiTransform{Float64}(
            Float32[1 1; 0 1.0f-4; 0 0]; mass = Float32[1, 2, 3]
        )
        coefficients = reshape([2.0, -3.0], :, 1, 1)
        x = inverse(tform, coefficients, coefficients)
        @test transform(tform, x) ≈ coefficients rtol = 1.0e-10
    end

    @testset "projection uses the stored basis" begin
        # This basis has full rank in `Float64` but rank one in `Float32`.
        rounded = [1.0 1.0; 1.0 1.00000001; 1.0 0.99999999]
        tform = LaplaceBeltramiTransform(rounded)
        x = inverse(tform, reshape(Float32[1, 2], :, 1, 1), [])
        @test vec(transform(tform, x)) ≈ [1.5, 1.5]
        @test inverse(tform, transform(tform, x), x) ≈ x
        @test_throws ArgumentError LaplaceBeltramiTransform(rounded; mass = [1, 2, 3])

        # Column scales do not affect the rank check, but numerical dependence that does
        # not show on the diagonal of a QR factor does.
        rescaled = Float32[1 0; 0 1.0f-7; 0 0]
        for weights in (ones(3), Matrix(1.0I, 3, 3))
            tform = LaplaceBeltramiTransform(rescaled; mass = weights)
            @test tform.projection * rescaled ≈ I
        end
        bidiagonal = Matrix(Bidiagonal(fill(0.1f0, 12), fill(0.995f0, 11), :U))
        @test_throws ArgumentError LaplaceBeltramiTransform(bidiagonal; mass = ones(12))
        @test_throws ArgumentError LaplaceBeltramiTransform(zeros(3, 2); mass = ones(3))

        # More modes than nodes cannot be recovered uniquely with a mass.
        wide = Float32[1 0 1; 0 1 1]
        for weights in (ones(2), Matrix(1.0I, 2, 2))
            @test_throws ArgumentError LaplaceBeltramiTransform(wide; mass = weights)
        end
        @test LaplaceBeltramiTransform(wide).projection ≈ pinv([1.0 0 1; 0 1 1])

        # Masses of other number types are converted to `Float64`.
        for weights in ([1, 2, 3], [2 1 0; 1 2 0; 0 0 1])
            @test LaplaceBeltramiTransform(rescaled; mass = big.(weights)).projection ≈
                LaplaceBeltramiTransform(rescaled; mass = Float64.(weights)).projection
        end

        # Other number types are converted before the projection is computed.
        tform = LaplaceBeltramiTransform(BigFloat[1 0; 1 1; 1 2])
        x = inverse(tform, reshape(Float32[1, 2], :, 1, 1), [])
        @test inverse(tform, transform(tform, x), x) ≈ x
    end

    @testset "operator convolution" begin
        tform = LaplaceBeltramiTransform(basis; mass)
        layer = OperatorConv(3 => 4, (modes,), tform)
        ps, st = Lux.setup(rng, layer)
        @test size(ps.weight) == (4, 3, modes)
        @test eltype(ps.weight) === Float32

        x = rand(rng, Float32, nodes, 3, 2)
        y, _ = layer(x, ps, st)

        # Encode, weight every mode with its own channel-mixing matrix, and decode.
        expected = similar(y)
        for batch in axes(x, 3)
            coefficients = tform.projection * x[:, :, batch]
            mixed = stack(mode -> ps.weight[:, :, mode] * coefficients[mode, :], 1:modes)
            expected[:, :, batch] = tform.basis * permutedims(mixed)
        end
        @test y ≈ expected
    end
end
