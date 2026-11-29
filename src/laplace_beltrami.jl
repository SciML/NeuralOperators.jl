"""
    laplace_beltrami_basis(
        points::AbstractMatrix{<:Real},
        elements::AbstractMatrix{<:Integer},
        modes::Integer,
    ) -> NamedTuple

Compute the leading eigenfunctions of the Laplace–Beltrami operator on a simplicial mesh
with linear finite elements. The discrete problem is

```math
K \\phi_i = \\lambda_i M \\phi_i,
```

where ``K`` is the stiffness (cotangent) matrix and ``M`` is the lumped mass matrix. The
mesh may consist of segments, triangles, or tetrahedra embedded in a space of any
dimension, so curves, flat or curved surfaces, and solids are all supported. No boundary
condition is imposed, which corresponds to natural (Neumann) boundaries.

The eigenproblem is solved densely, so memory grows with the square of the number of
nodes, which suits meshes of a few thousand nodes. For larger meshes, compute the basis
with a sparse eigensolver and pass it to [`LaplaceBeltramiTransform`](@ref) directly.

# Arguments

- `points`: Node coordinates with size `(dimension, nodes)`.
- `elements`: One-based node indices of each simplex with size
  `(vertices_per_element, elements)`.
- `modes`: Number of eigenfunctions to compute.

# Returns

A `NamedTuple` with fields

- `eigenvalues`: The `modes` smallest eigenvalues in ascending order.
- `basis`: The matching eigenfunctions sampled at the nodes, with size `(nodes, modes)`,
  normalized so that `basis' * Diagonal(mass) * basis ≈ I`.
- `mass`: The diagonal of the lumped mass matrix, which is the volume associated with each
  node.

# Examples

The eigenvalues of a unit segment approach ``(k \\pi)^2``:

```jldoctest
julia> points = reshape(range(0, 1; length=101), 1, :);

julia> elements = [i + j for j in 0:1, i in 1:100];

julia> (; eigenvalues, basis, mass) = laplace_beltrami_basis(points, elements, 3);

julia> println(round.(Int, eigenvalues ./ π^2))
[0, 1, 4]

julia> LaplaceBeltramiTransform(basis; mass)
LaplaceBeltramiTransform{Float32}(nodes=101, modes=3)
```
"""
function laplace_beltrami_basis(
        points::AbstractMatrix{<:Real}, elements::AbstractMatrix{<:Integer}, modes::Integer
    )
    stiffness, mass = mesh_laplacian(points, elements)
    all(>(0), mass) || throw(ArgumentError("every node must belong to an element"))

    # With a diagonal mass matrix the generalized problem reduces to a standard symmetric
    # one for `sqrt.(mass) .* basis`.
    scale = inv.(sqrt.(mass))
    stiffness .*= scale .* scale'
    eigenvalues, vectors = eigen!(Symmetric(stiffness), 1:modes)

    return (; eigenvalues, basis = scale .* vectors, mass)
end

# Linear finite element stiffness matrix and lumped mass vector of a simplicial mesh.
function mesh_laplacian(points::AbstractMatrix{<:Real}, elements::AbstractMatrix{<:Integer})
    # Differences and Gram matrices are formed in `Float64` regardless of the coordinate
    # type, so that `Float32` coordinates of slender elements or large integer
    # coordinates neither lose rank nor overflow.
    points = Float64.(points)
    nodes = size(points, 2)
    simplex_dimension = size(elements, 1) - 1
    stiffness = zeros(Float64, nodes, nodes)
    mass = zeros(Float64, nodes)

    # Rows are the gradients of the barycentric coordinates with respect to the local
    # coordinates of the simplex.
    barycentric = [-ones(1, simplex_dimension); I(simplex_dimension)]

    for element in eachcol(elements)
        edges = points[:, element[2:end]] .- points[:, element[1]]
        metric = Symmetric(edges' * edges)
        volume = sqrt(det(metric)) / factorial(simplex_dimension)

        stiffness[element, element] .+= volume .* (barycentric * (metric \ barycentric'))
        mass[element] .+= volume / (simplex_dimension + 1)
    end

    return stiffness, mass
end
