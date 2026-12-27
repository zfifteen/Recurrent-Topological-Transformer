# Topology and invariants

[Home](../README.md) · [Worked example](matched-example.md) · [Code](../rtt.py)

## Which graph?

Each vertex represents one byte position. An entry M[i,j] means position i reads position j. The corresponding information flow goes from j to i. All selected edges go forward in position order. This graph has no directed feedback cycle. Recurrence happens between passes.

The time order gives every clique a unique compatible ordering. For this restricted family, counting cliques in the underlying undirected graph gives the same simplices as respecting their forward ordering. This simplification fails in general directed networks with reciprocal edges.

## From edges to filled shapes

The flag complex contains a simplex for each fully connected set of vertices. A single edge is a one-dimensional simplex. Three mutually linked vertices include a filled triangle. Four include a solid tetrahedron and all its faces.

A square with no diagonals has one independent loop. Add one diagonal and it becomes two filled triangles. The outside perimeter still exists as a graph cycle, but now equals the sum of the two triangle boundaries. Its homology class vanishes.

A loop in this sense need not support a round trip in the direction of the arrows. It is a property of how the selected routes fit together.

## Computing the first two Betti numbers

All arithmetic here uses the field with two elements. An edge column in the first boundary matrix has a one at each endpoint. A triangle column in the second has a one at each of its three edges. Addition is XOR. Each triangle boundary hits each vertex twice, so applying the two boundaries in succession gives zero.

Let V and E count vertices and edges. Let r1 and r2 be the ranks of the two boundary matrices. Rank-nullity gives

$$\beta_0 = V-r_1, \qquad \beta_1 = E-r_1-r_2.$$

The first counts connected components. The second counts independent cycles after factoring out triangle boundaries. Triangles may have dependent boundaries, so subtracting the raw triangle count can give an impossible negative answer.

The implementation stores a binary column as an integer. Its highest set bit selects the pivot. If a pivot already exists, XOR removes it. Otherwise the column increases the rank. This gives exact integer counts even though the preceding attention scores are floating point.

Edges and triangles suffice for these two ranks. A higher-dimensional void requires more information. In particular, a zero first Betti number does not establish that every higher Betti number vanishes.

## Three controls with known answers

**Dense causal support.** Every pair has exactly one forward edge. Every subset is a simplex. The complete complex is a single filled simplex of dimension N minus one. It contracts to a point, so every positive-dimensional Betti number vanishes. This statement concerns the binary support. Different attention weights on that support can still implement very different computations.

**One predecessor.** Every position after the first selects exactly one earlier key. Following predecessors reaches position zero. The graph is connected and has N minus one edges, hence it is a tree. It can change its routes while keeping zero loops.

**Two predecessors.** Each new position can close at most one triangle with its two earlier keys. Every such triangle introduces an edge absent from the boundaries of all previous triangles, so those columns are independent. Thus r2 equals the triangle count. For fixed length and exactly two previous keys wherever available, the first Betti number adds no information beyond the number of triangles. This is a useful negative control. The [swap rule](triangle-routing.md) fills every potential loop at k = 2. Expansion may select a third predecessor, so this identity need not hold for that policy.

These arguments also imply that the default routing rule always gives one component for nonempty input. A measured value above one would indicate a bug or a different routing rule.

## Snapshots and persistence

A sequence of Betti numbers cannot identify which individual loops survived. A threshold sweep on a single frozen weighted graph can define nested complexes suitable for persistent homology. Successive recurrent graphs can both gain and lose edges. Tracking features across those steps requires a construction such as zigzag persistence with explicit maps. Neither operation is implemented here.
