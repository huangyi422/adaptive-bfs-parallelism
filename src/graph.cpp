#include "graph.h"

#include <fstream>
#include <stdexcept>
#include <utility>
#include <algorithm>

Graph load_graph(const std::string& filename) {
    std::ifstream fin(filename);

    if (!fin) {
        throw std::runtime_error("Cannot open graph file: " + filename);
    }

    int n;
    long long m;

    if (!(fin >> n >> m) || n < 0 || m < 0) {
        throw std::runtime_error("Invalid graph header");
    }

    // Temporarily store the input edges.
    std::vector<std::pair<int, int>> input_edges;
    input_edges.reserve(static_cast<std::size_t>(m));

    // Count the outgoing degree of each vertex.
    std::vector<long long> degree(n, 0);

    for (long long i = 0; i < m; ++i) {
        int u, v;

        if (!(fin >> u >> v)) {
            throw std::runtime_error("Invalid edge data");
        }

        if (u < 0 || u >= n || v < 0 || v >= n) {
            throw std::runtime_error("Vertex ID out of range");
        }

        input_edges.emplace_back(u, v);
        degree[u]++;
    }

    //Transform into CSR structure
    Graph g;
    g.num_vertices = n;
    g.num_edges = m;

    g.offsets.resize(n + 1);
    g.offsets[0] = 0;

    for (int v = 0; v < n; ++v) {
        g.offsets[v + 1] = g.offsets[v] + degree[v];
    }

    g.edges.resize(static_cast<std::size_t>(m));

    std::vector<long long> cursor = g.offsets;

    for (const auto& edge : input_edges) {
        int u = edge.first;
        int v = edge.second;

        g.edges[static_cast<std::size_t>(cursor[u]++)] = v;
    }

    return g;
}
