#ifndef GRAPH_H
#define GRAPH_H

#include <vector>
#include <string>

struct Graph {
    int num_vertices;
    long long num_edges;

    std::vector<long long> offsets;
    std::vector<int> edges;

    long long degree(int v) const {
        return offsets[v + 1] - offsets[v];
    }
};

Graph load_graph(const std::string& filename);

#endif