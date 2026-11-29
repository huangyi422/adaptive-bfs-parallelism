#include "graph.h"
#include "bfs.h"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <vector>
#include <algorithm>

using Clock = std::chrono::steady_clock;

int main(int argc, char* argv[]) {
    if (argc < 2 || argc > 3) {
        std::cerr
            << "Usage: ./parallel_bfs <graph_file> [source]\n";
        return 1;
    }

    try {
        std::string filename = argv[1];
        int source = (argc == 3) ? std::stoi(argv[2]) : 0;

        Graph g = load_graph(filename);

        std::cout << "Graph loaded successfully.\n";
        std::cout << "Vertices: " << g.num_vertices << "\n";
        std::cout << "Edges: " << g.num_edges << "\n";
        std::cout << "Source: " << source << "\n\n";

        std::vector<int> dist_seq;
        std::vector<int> dist_adaptive;

        dist_seq = bfs_sequential(g, source);

        dist_adaptive = bfs_adaptive(g, source);

        bool adaptive_correct = (dist_seq == dist_adaptive);

        std::cout << "Correctness verification:\n";

        std::cout << "Adaptive BFS: "
                  << (adaptive_correct ? "PASS" : "FAIL")
                  << "\n\n";

        if (!adaptive_correct) {
            throw std::runtime_error(
                "Parallel BFS produced incorrect distances"
            );
        }

        long long reachable_vertices = 0;
        for (int d : dist_seq) {
            if (d != -1) {
                ++reachable_vertices;
            }
        }
        std::cout << "Reachable vertices: "
                << reachable_vertices << '\n';

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
