#ifndef BFS_H
#define BFS_H

#include "graph.h"
#include <vector>
#define SMALL_WORK_THRESHOLD 1024
#define SKEW_THRESHOLD 4

// Returns the shortest-path distance from source to every vertex.
// -1 means the vertex is unreachable.
std::vector<int> bfs_sequential(
    const Graph& g,
    int source
);

// Parallel BFS using static scheduling
std::vector<int> bfs_static(
    const Graph& g,
    int source
);

// Parallel BFS using guided scheduling
std::vector<int> bfs_guided(
    const Graph& g,
    int source
);

std::vector<int> bfs_edge_balanced(
    const Graph&, 
    int
);

std::vector<int> bfs_adaptive(
    const Graph&, 
    int
);

#endif
