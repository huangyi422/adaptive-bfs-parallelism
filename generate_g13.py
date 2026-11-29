#!/usr/bin/env python3
"""
Generate G13: Multi-Level Dominant-Ratio Benchmark.

Graph format:
    n m
    u0 v0
    u1 v1
    ...

The graph is directed, has no self-loops or duplicate (u, v) edges,
and every generated vertex is reachable from source vertex 0.

Each controlled frontier has:
    - 62,500 vertices
    - 25,000 nonzero-degree vertices
    - 100,000 outgoing edges
    - a prescribed dominant-workload ratio from 0.5 to 2.5

The ratio schedule contains:
    - 2 levels for each ratio 0.5, 0.6, ..., 1.4
    - 6 levels for each ratio 1.5, 1.6, ..., 2.0
    - 2 levels for each ratio 2.1, 2.2, ..., 2.5

Run:
    python3 generate_g13.py [output_graph.txt]

The script also writes output_graph_schedule.csv.
"""

import csv
import random
import sys
from pathlib import Path

THREADS = 4
TOTAL_EDGES_PER_LEVEL = 100_000
FRONTIER_SIZE = 62_500
ACTIVE_VERTICES = 25_000
SINK_VERTICES = FRONTIER_SIZE - ACTIVE_VERTICES
OUTPUT_BUFFER_LINES = 100_000
RANDOM_SEED = 130013


def build_ratio_schedule():
    # Integer tenths avoid floating-point accumulation in the ratio grid.
    ratios_tenths = list(range(5, 26))  # 0.5 through 2.5
    schedule = []

    for ratio10 in ratios_tenths:
        repeats = 6 if 15 <= ratio10 <= 20 else 2
        schedule.extend([ratio10] * repeats)

    # Spread repeated ratios across the traversal rather than grouping them.
    # The seed makes the graph and its level order reproducible.
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(schedule)
    return schedule


def emit_edges(out, edge_iter, buffer):
    for u, v in edge_iter:
        buffer.append(f"{u} {v}\n")
        if len(buffer) >= OUTPUT_BUFFER_LINES:
            out.write("".join(buffer))
            buffer.clear()


def main():
    graph_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("G13.txt")
    schedule_path = graph_path.with_name(graph_path.stem + "_schedule.csv")

    schedule = build_ratio_schedule()
    controlled_levels = len(schedule)

    # Vertex 0 is the source. Each layer contains FRONTIER_SIZE vertices.
    # There is one initial layer plus one destination layer per controlled level.
    num_layers = controlled_levels + 1
    num_vertices = 1 + num_layers * FRONTIER_SIZE

    # The source connects to every vertex in layer 0.
    # Each controlled frontier contributes exactly TOTAL_EDGES_PER_LEVEL edges.
    num_edges = FRONTIER_SIZE + controlled_levels * TOTAL_EDGES_PER_LEVEL

    def layer_start(layer):
        return 1 + layer * FRONTIER_SIZE

    buffer = []
    metadata = []

    with graph_path.open("w", buffering=1 << 20) as out:
        out.write(f"{num_vertices} {num_edges}\n")

        # Initial BFS expansion: source 0 discovers the first frontier.
        emit_edges(
            out,
            ((0, layer_start(0) + j) for j in range(FRONTIER_SIZE)),
            buffer,
        )

        for level_index, ratio10 in enumerate(schedule):
            # D = P * d_max / W, so d_max = D * W / P.
            # All values are integral for W=100,000, P=4, and D in 0.1 steps.
            d_max = ratio10 * (TOTAL_EDGES_PER_LEVEL // (THREADS * 10))
            remaining_edges = TOTAL_EDGES_PER_LEVEL - d_max

            # Distribute the remaining edges as evenly as possible over
            # the other ACTIVE_VERTICES - 1 active vertices.
            other_count = ACTIVE_VERTICES - 1
            base, extra = divmod(remaining_edges, other_count)

            degrees = [d_max]
            degrees.extend(
                base + (1 if i < extra else 0)
                for i in range(other_count)
            )

            assert len(degrees) == ACTIVE_VERTICES
            assert sum(degrees) == TOTAL_EDGES_PER_LEVEL
            assert max(degrees) == d_max
            assert min(degrees) >= 1
            assert d_max <= FRONTIER_SIZE

            source_base = layer_start(level_index)
            target_base = layer_start(level_index + 1)

            # Assign destinations cyclically across the next layer.
            # Every target is reached because the first FRONTIER_SIZE edge
            # positions cover all target indices. Each individual source has
            # degree <= FRONTIER_SIZE, so it never repeats a destination.
            edge_cursor = 0
            def level_edges():
                nonlocal edge_cursor
                for local_source, degree in enumerate(degrees):
                    source = source_base + local_source
                    start = edge_cursor % FRONTIER_SIZE
                    for j in range(degree):
                        target_index = (start + j) % FRONTIER_SIZE
                        yield source, target_base + target_index
                    edge_cursor += degree

            emit_edges(out, level_edges(), buffer)

            actual_ratio = THREADS * d_max / TOTAL_EDGES_PER_LEVEL
            metadata.append({
                "controlled_level": level_index + 1,
                "frontier_size": FRONTIER_SIZE,
                "active_vertices": ACTIVE_VERTICES,
                "total_edges": TOTAL_EDGES_PER_LEVEL,
                "max_degree": d_max,
                "target_dominant_ratio": f"{ratio10 / 10:.1f}",
                "actual_dominant_ratio": f"{actual_ratio:.6f}",
                "repeat_index_for_ratio": "",
            })

        if buffer:
            out.write("".join(buffer))

    # Annotate the occurrence number of each ratio in the shuffled schedule.
    seen = {}
    for row, ratio10 in zip(metadata, schedule):
        seen[ratio10] = seen.get(ratio10, 0) + 1
        row["repeat_index_for_ratio"] = seen[ratio10]

    with schedule_path.open("w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=list(metadata[0].keys()))
        writer.writeheader()
        writer.writerows(metadata)

    print("G13 generated successfully.")
    print(f"Graph file: {graph_path}")
    print(f"Schedule file: {schedule_path}")
    print(f"Vertices: {num_vertices:,}")
    print(f"Edges: {num_edges:,}")
    print(f"Controlled BFS levels: {controlled_levels}")
    print(f"Frontier size per controlled level: {FRONTIER_SIZE:,}")
    print(f"Outgoing edges per controlled level: {TOTAL_EDGES_PER_LEVEL:,}")
    print(f"Active vertices per controlled level: {ACTIVE_VERTICES:,}")
    print("Target ratios: 0.5, 0.6, ..., 2.4, 2.5")
    print("Repetitions: 2 each, except 1.5 through 2.0 which appear 6 times.")
    print("The initial source expansion is a separate setup level, not a controlled level.")


if __name__ == "__main__":
    main()
