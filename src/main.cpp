#include "graph.h"
#include "bfs.h"

#include <iostream>
#include <iomanip>
#include <chrono>
#include <stdexcept>
#include <vector>
#include <algorithm>

using Clock = std::chrono::steady_clock;

template <typename Function>
double measure_median_ms(Function function) {
    // Warm-up runs
    for (int i = 0; i < 5; ++i) {
        function();
    }

    std::vector<double> times;

    // Actual measurements
    for (int i = 0; i < 50; ++i) {
        auto start = Clock::now();

        function();

        auto finish = Clock::now();

        double elapsed =
            std::chrono::duration<double, std::milli>(
                finish - start
            ).count();

        times.push_back(elapsed);
    }

    std::sort(times.begin(), times.end());
    /*int mid = times.size() / 2;
    double t = 0;
    for(int i=-3; i<=3; i++) t+=times[mid+i];*/

    return times[times.size() / 2];
}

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
        std::vector<int> dist_static;
        std::vector<int> dist_guided;
        std::vector<int> dist_edge;
        std::vector<int> dist_adaptive;

        double time_seq = measure_median_ms([&]() {
            dist_seq = bfs_sequential(g, source);
        });

        double time_static = measure_median_ms([&]() {
            dist_static = bfs_static(g, source);
        });

        double time_guided = measure_median_ms([&]() {
            dist_guided = bfs_guided(g, source);
        });

        double time_edge = measure_median_ms([&]() {
            dist_edge = bfs_edge_balanced(g, source);
        });

        double time_adaptive = measure_median_ms([&]() {
            dist_adaptive = bfs_adaptive(g, source);
        });

        // Check correctness.
        bool static_correct = (dist_seq == dist_static);
        bool guided_correct = (dist_seq == dist_guided);
        bool edge_correct = (dist_seq == dist_edge);
        bool adaptive_correct = (dist_seq == dist_adaptive);

        std::cout << "Correctness verification:\n";

        std::cout << "Static BFS: "
                  << (static_correct ? "PASS" : "FAIL")
                  << "\n";

        std::cout << "Guided BFS: "
                  << (guided_correct ? "PASS" : "FAIL")
                  << "\n";

        std::cout << "Edge BFS: "
                  << (edge_correct ? "PASS" : "FAIL")
                  << "\n";

        std::cout << "Adaptive BFS: "
                  << (adaptive_correct ? "PASS" : "FAIL")
                  << "\n\n";

        if (!static_correct || !guided_correct || !edge_correct || !adaptive_correct) {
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

        std::cout << std::fixed << std::setprecision(4);

        std::cout << "Performance:\n";
        std::cout << "Sequential BFS: "
                  << time_seq << " ms\n";

        std::cout << "Static BFS:     "
                  << time_static << " ms\n";

        std::cout << "Guided BFS:     "
                  << time_guided << " ms\n";

        std::cout << "Edge BFS:     "
                  << time_edge << " ms\n";

        std::cout << "Adaptive BFS:     "
                  << time_adaptive << " ms\n";

        std::cout << "\nSpeedup:\n";

        std::cout << "Static: "
                  << time_seq / time_static << "x\n";

        std::cout << "Guided: "
                  << time_seq / time_guided << "x\n";
        
        std::cout << "Edge: "
                  << time_seq / time_edge << "x\n";

        std::cout << "Adaptive: "
                  << time_seq / time_adaptive << "x\n";

        std::cout << "\nImprovement: "
                  << time_guided / time_adaptive <<"\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
