#include "bfs.h"

#include <stdexcept>
#include <vector>

std::vector<int> bfs_sequential(
    const Graph& g,
    int source
) {
    if (source < 0 || source >= g.num_vertices) {
        throw std::runtime_error("Invalid BFS source");
    }

    // -1 means that a vertex has not been visited.
    std::vector<int> dist(g.num_vertices, -1);

    // Use an array as a queue.
    std::vector<int> queue(g.num_vertices);

    int head = 0;
    int tail = 0;

    // Initialize BFS.
    dist[source] = 0;
    queue[tail++] = source;

    // Level-synchronous BFS.
    while (head < tail) {
        int u = queue[head++];

        for (long long i = g.offsets[u]; i < g.offsets[u + 1]; ++i) {
            int v = g.edges[static_cast<std::size_t>(i)];
            if (dist[v] == -1) {
                dist[v] = dist[u] + 1;
                if(g.degree(v)>0) queue[tail++] = v;
            }
        }
    }

    return dist;
}
