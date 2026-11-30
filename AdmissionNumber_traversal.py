"""Path Traversal Lab: Parts A to D (BFS, DFS, and path reconstruction).

The assignment requires the submitted filename to include your admission
number. Rename this file to match that requirement before submission.
"""

# Given network (undirected), copied from the assignment.
graph = {
    0: [1, 3],
    1: [0, 2],
    2: [1],
    3: [0, 4, 7],
    4: [3, 5, 6, 7],
    5: [4, 6],
    6: [4, 5, 7],
    7: [3, 4, 6],
}

SOURCE = 0
DESTINATION = 7


# Part A: Breadth-First Search (BFS)
def bfs(graph, start, parents=None):
    """Visit genes breadth-first and return visit order.

    If a dictionary is passed as ``parents``, record the first gene from
    which each newly discovered gene was reached.
    """
    visited = []
    discovered = {start}
    queue = [start]
    if parents is not None:
        parents[start] = None

    while queue:
        current = queue.pop(0)
        visited.append(current)
        print(f"Currently visiting gene: {current}")

        # Neighbours are already in ascending order in the supplied graph.
        for neighbour in graph[current]:
            if neighbour not in discovered:
                discovered.add(neighbour)
                queue.append(neighbour)
                if parents is not None:
                    parents[neighbour] = current

        # Print once after all neighbours have been checked in this iteration.
        print(f"Visited genes: {visited}")

    return visited


# Part B: Depth-First Search (DFS)
def dfs(graph, start, parents=None):
    """Visit every reachable gene depth-first and return visit order.

    Recursion follows one neighbour fully before moving to the next. This
    also ensures each parent is the gene actually visited immediately before
    its child in the depth-first exploration.
    """
    visited = []
    discovered = set()
    if parents is not None:
        parents[start] = None

    def visit(current):
        discovered.add(current)
        visited.append(current)
        print(f"Currently visiting gene: {current}")
        print(f"Visited genes: {visited}")

        # Recurse through the already sorted neighbors, smallest first.
        for neighbour in graph[current]:
            if neighbour not in discovered:
                if parents is not None:
                    parents[neighbour] = current
                visit(neighbour)

    visit(start)
    return visited


# Part D helper: rebuild a source-to-destination path from parent links.
def rebuild_path(parents, destination):
    """Rebuild a path by following parent links back to the source."""
    path = []
    current = destination

    while current is not None:
        path.append(current)
        current = parents[current]

    path.reverse()
    return path


if __name__ == "__main__":
    # Part C: Run both traversals from gene 0.
    bfs_parents = {}
    print("Part A: BFS traversal")
    bfs_path = bfs(graph, SOURCE, bfs_parents)
    print(f"Part C - BFS traversal path: {bfs_path}")

    dfs_parents = {}
    print("\nPart B: DFS traversal")
    dfs_path = dfs(graph, SOURCE, dfs_parents)
    print(f"Part C - DFS traversal path: {dfs_path}")

    # Part D: Reconstruct each path using its own parents dictionary.
    path_bfs = rebuild_path(bfs_parents, DESTINATION)
    print(f"Part D - BFS path from {SOURCE} to {DESTINATION}: {path_bfs}")
    print(f"Part D - BFS path interactions (edges): {len(path_bfs) - 1}")

    path_dfs = rebuild_path(dfs_parents, DESTINATION)
    print(f"Part D - DFS path from {SOURCE} to {DESTINATION}: {path_dfs}")
    print(f"Part D - DFS path interactions (edges): {len(path_dfs) - 1}")
