# Part E: Compare BFS and DFS

BFS visits genes in increasing distance from the starting gene. It uses a
first-in, first-out queue, so it finishes exploring the genes at one distance
before moving farther away. DFS follows one route as far as possible before
backtracking; this implementation uses recursion and visits neighbours in
ascending order.

The traversal orders are different: BFS visits `[0, 1, 3, 2, 4, 7, 5, 6]`,
while DFS visits `[0, 1, 2, 3, 4, 5, 6, 7]`. The BFS parent links give the path
`[0, 3, 7]`, which has 2 interactions. The DFS parent links give
`[0, 3, 4, 5, 6, 7]`, which has 5 interactions. BFS gives the shorter path in
this network because its queue explores by distance and guarantees a shortest
path in an unweighted graph. DFS explores deeply and does not generally
guarantee a shortest path.

# Part F: Biological reflection

In a biological interaction network, BFS could help find the fewest known
protein-interaction steps between a signal-source protein and a response
protein. A research question could be: what is the shortest interaction
route from a receptor protein to a protein that activates a stress-response
gene?

DFS could help explore a connected route through a network, then backtrack to
examine other routes. A research question could be: which proteins and genes
are reachable from a selected pathway gene when following known interactions
and exploring each route in depth?
