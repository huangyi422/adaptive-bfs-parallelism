
#!/usr/bin/env python3

"""
Generate four controlled BFS benchmark graphs:

    G7  - Alternating uniform and skewed workload
    G8  - Heavy-tailed / power-law degree distribution
    G9  - Gradually changing degree imbalance
    G11 - Burst-and-decay frontier workload

Properties:
    - Approximately 1,000,000 vertices per graph
    - More than 10,000,000 directed edges per graph
    - Source vertex is always 0
    - Every vertex is reachable from source 0
    - No duplicate directed edges
    - No self-loops
    - Edges connect consecutive BFS layers only

Output format:
    n m
    u0 v0
    u1 v1
    ...

Usage:
    python3 generate_graphs.py

    python3 generate_graphs.py --out-dir data --seed 42
"""

import argparse
import math
import os
import random


NUM_VERTICES = 1_000_000
DEFAULT_SEED = 42
OUTPUT_BUFFER_SIZE = 100_000


# ------------------------------------------------------------
# Degree distribution helpers
# ------------------------------------------------------------

def uniform_degrees(n, degree):
    """Every vertex receives approximately the same degree."""
    return [degree] * n


def grouped_degrees(n, groups):
    """
    Generate a degree distribution from groups.

    groups:
        [
            (percentage, degree),
            (percentage, degree),
            ...
        ]

    The final group receives any remaining vertices.
    """
    result = []
    assigned = 0

    for i, (percentage, degree) in enumerate(groups):
        if i == len(groups) - 1:
            count = n - assigned
        else:
            count = int(n * percentage)

        result.extend([degree] * count)
        assigned += count

    return result


def powerlaw_degrees(n, base_degree, scale, rng, max_degree):
    """
    Generate a heavy-tailed degree distribution.

    degree(rank) = base_degree + scale / sqrt(rank + 1)

    The resulting degrees are shuffled so that high-degree
    vertices are not concentrated at the beginning of a layer.
    """
    degrees = []

    for rank in range(n):
        extra = int(scale / math.sqrt(rank + 1))
        degree = base_degree + extra
        degree = min(degree, max_degree)
        degrees.append(degree)

    rng.shuffle(degrees)
    return degrees


def prepare_degrees(degrees, src_count, dst_count):
    """
    Ensure every source has enough outgoing edges to reach
    all destination vertices collectively.

    Each source must have at least ceil(dst_count / src_count)
    outgoing edges.
    """
    minimum = (dst_count + src_count - 1) // src_count

    for i, degree in enumerate(degrees):
        if degree < minimum:
            degrees[i] = minimum

        if degrees[i] > dst_count:
            raise ValueError(
                f"Degree {degrees[i]} exceeds destination layer size "
                f"{dst_count}"
            )

    return degrees


# ------------------------------------------------------------
# Graph definitions
# ------------------------------------------------------------

def build_graph_specs(seed):
    rng = random.Random(seed)

    # G7, G8 and G9 use the same layer sizes.
    normal_layers = [
        1,
        100_000,
        150_000,
        200_000,
        200_000,
        200_000,
        149_999
    ]

    graphs = {}

    # --------------------------------------------------------
    # G7: Alternating uniform and highly skewed workload
    # --------------------------------------------------------

    g7 = [
        uniform_degrees(1, 100_000),

        # Large uniform frontier
        uniform_degrees(100_000, 32),

        # Highly skewed frontier
        grouped_degrees(
            150_000,
            [
                (0.90, 4),
                (0.09, 20),
                (0.01, 1000)
            ]
        ),

        # Uniform frontier
        uniform_degrees(200_000, 40),

        # Another highly skewed frontier
        grouped_degrees(
            200_000,
            [
                (0.95, 4),
                (0.04, 50),
                (0.01, 1000)
            ]
        ),

        # Return to uniform workload
        uniform_degrees(200_000, 20)
    ]

    graphs["G7"] = (normal_layers, g7)

    # --------------------------------------------------------
    # G8: Heavy-tailed / power-law workload
    # --------------------------------------------------------

    g8 = [
        uniform_degrees(1, 100_000),

        powerlaw_degrees(
            100_000, 2, 5000, rng, 150_000
        ),

        powerlaw_degrees(
            150_000, 2, 3500, rng, 200_000
        ),

        powerlaw_degrees(
            200_000, 1, 3000, rng, 200_000
        ),

        powerlaw_degrees(
            200_000, 1, 2500, rng, 200_000
        ),

        powerlaw_degrees(
            200_000, 1, 2000, rng, 149_999
        )
    ]

    graphs["G8"] = (normal_layers, g8)

    # --------------------------------------------------------
    # G9: Gradually changing degree imbalance
    # --------------------------------------------------------

    g9 = [
        uniform_degrees(1, 100_000),

        # Uniform
        uniform_degrees(100_000, 32),

        # Mild imbalance
        grouped_degrees(
            150_000,
            [
                (0.90, 20),
                (0.10, 100)
            ]
        ),

        # Moderate imbalance
        grouped_degrees(
            200_000,
            [
                (0.95, 8),
                (0.05, 200)
            ]
        ),

        # Strong imbalance
        grouped_degrees(
            200_000,
            [
                (0.99, 4),
                (0.01, 1000)
            ]
        ),

        # Moderate imbalance again
        grouped_degrees(
            200_000,
            [
                (0.90, 10),
                (0.10, 100)
            ]
        )
    ]

    graphs["G9"] = (normal_layers, g9)

    # --------------------------------------------------------
    # G11: Burst-and-decay workload
    # --------------------------------------------------------

    burst_layers = [
        1,
        400_000,
        10_000,
        300_000,
        20_000,
        200_000,
        69_999
    ]

    g11 = [
        # Root creates a broad frontier
        uniform_degrees(1, 400_000),

        # Broad frontier, low degree
        uniform_degrees(400_000, 5),

        # Narrow frontier, high degree
        uniform_degrees(10_000, 500),

        # Broad frontier, moderate degree
        uniform_degrees(300_000, 20),

        # Narrow frontier, high degree
        uniform_degrees(20_000, 300),

        # Broad frontier, relatively low degree
        uniform_degrees(200_000, 10)
    ]

    graphs["G11"] = (burst_layers, g11)

    return graphs


# ------------------------------------------------------------
# Edge generation
# ------------------------------------------------------------

def write_layer_edges(
    file,
    src_start,
    src_count,
    dst_start,
    dst_count,
    degrees,
    rng,
    buffer
):
    """
    Generate unique edges from one BFS layer to the next.

    First, every destination vertex is assigned at least one
    incoming edge.

    Then, additional edges are generated without duplicates.

    For source i, its guaranteed destination vertices are:

        i, i + src_count, i + 2 * src_count, ...

    This guarantees that every destination vertex is covered.
    """

    for i in range(src_count):
        source = src_start + i
        degree = degrees[i]

        # Guaranteed edges: collectively cover the entire
        # destination layer.
        targets = set(range(i, dst_count, src_count))

        # Generate additional unique destinations.
        while len(targets) < degree:
            target = rng.randrange(dst_count)

            if target not in targets:
                targets.add(target)

        # Write the edges.
        for target in targets:
            destination = dst_start + target

            buffer.append(f"{source} {destination}\n")

            if len(buffer) >= OUTPUT_BUFFER_SIZE:
                file.writelines(buffer)
                buffer.clear()

    return buffer


# ------------------------------------------------------------
# Graph generation
# ------------------------------------------------------------

def generate_graph(name, layers, degree_layers, out_dir, seed):
    rng = random.Random(seed)

    if sum(layers) != NUM_VERTICES:
        raise ValueError(
            f"{name}: layer sizes sum to {sum(layers)}, "
            f"expected {NUM_VERTICES}"
        )

    if len(degree_layers) != len(layers) - 1:
        raise ValueError(
            f"{name}: expected {len(layers) - 1} degree layers, "
            f"got {len(degree_layers)}"
        )

    # Calculate starting vertex ID of every layer.
    offsets = []
    current = 0

    for count in layers:
        offsets.append(current)
        current += count

    # Validate and calculate the exact number of edges.
    total_edges = 0

    for level in range(len(layers) - 1):
        src_count = layers[level]
        dst_count = layers[level + 1]

        degrees = prepare_degrees(
            degree_layers[level],
            src_count,
            dst_count
        )

        if len(degrees) != src_count:
            raise ValueError(
                f"{name}, level {level}: incorrect degree count"
            )

        total_edges += sum(degrees)

    os.makedirs(out_dir, exist_ok=True)

    output_path = os.path.join(out_dir, f"{name}.txt")

    print()
    print("=" * 60)
    print(f"Generating {name}")
    print("=" * 60)
    print(f"Vertices: {NUM_VERTICES:,}")
    print(f"Edges:    {total_edges:,}")
    print(f"Layers:   {len(layers)}")
    print()

    print("Layer information:")

    for level, count in enumerate(layers):
        if level < len(layers) - 1:
            degrees = degree_layers[level]
            print(
                f"  L{level}: {count:>8,} vertices, "
                f"{sum(degrees):>12,} outgoing edges, "
                f"avg degree = {sum(degrees) / count:.2f}, "
                f"max degree = {max(degrees):,}"
            )
        else:
            print(f"  L{level}: {count:>8,} vertices (sinks)")

    if total_edges <= 10_000_000:
        raise ValueError(
            f"{name} has only {total_edges:,} edges; "
            "expected more than 10 million"
        )

    buffer = []

    with open(output_path, "w", buffering=1024 * 1024) as file:
        # Existing C++ loader expects n m as the first line.
        file.write(f"{NUM_VERTICES} {total_edges}\n")

        for level in range(len(layers) - 1):
            src_count = layers[level]
            dst_count = layers[level + 1]

            print(
                f"Generating L{level} -> L{level + 1}...",
                flush=True
            )

            buffer = write_layer_edges(
                file=file,
                src_start=offsets[level],
                src_count=src_count,
                dst_start=offsets[level + 1],
                dst_count=dst_count,
                degrees=degree_layers[level],
                rng=rng,
                buffer=buffer
            )

        if buffer:
            file.writelines(buffer)

    print()
    print(f"{name} generated successfully.")
    print(f"Output: {output_path}")
    print(f"Vertices: {NUM_VERTICES:,}")
    print(f"Edges: {total_edges:,}")
    print(f"File size: {os.path.getsize(output_path) / (1024**2):.2f} MB")

    return total_edges


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate controlled parallel BFS benchmark graphs."
    )

    parser.add_argument(
        "--out-dir",
        default="data",
        help="Output directory (default: data)"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed (default: 42)"
    )

    args = parser.parse_args()

    graphs = build_graph_specs(args.seed)

    print("Controlled BFS Graph Generator")
    print(f"Vertices per graph: {NUM_VERTICES:,}")
    print(f"Random seed: {args.seed}")
    print(f"Output directory: {args.out_dir}")

    results = {}

    for name, (layers, degrees) in graphs.items():
        # Give each graph an independent deterministic seed.
        graph_seed = args.seed + sum(ord(c) for c in name)

        edge_count = generate_graph(
            name=name,
            layers=layers,
            degree_layers=degrees,
            out_dir=args.out_dir,
            seed=graph_seed
        )

        results[name] = edge_count

    print()
    print("=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)

    for name, edge_count in results.items():
        print(f"{name}: {NUM_VERTICES:,} vertices, {edge_count:,} edges")

    print()
    print("All graphs generated successfully.")


if __name__ == "__main__":
    main()

