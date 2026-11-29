
import random
import os

N = 1_000_000
SEED = 42
OUT_DIR = "data"

os.makedirs(OUT_DIR, exist_ok=True)


def write_graph(filename, n, m, edge_generator):
    """Write an edge list in the format expected by the C++ loader."""
    path = os.path.join(OUT_DIR, filename)
    print(f"Generating {path}: V={n:,}, E={m:,}")

    with open(path, "w", buffering=1024 * 1024) as f:
        f.write(f"{n} {m}\n")

        batch = []
        for u, v in edge_generator:
            batch.append(f"{u} {v}\n")

            if len(batch) >= 100_000:
                f.writelines(batch)
                batch.clear()

        if batch:
            f.writelines(batch)

    print(f"Finished: {path}")


def random_target(rng, u, n):
    """Choose a destination different from u."""
    return (u + rng.randrange(1, n)) % n


# --------------------------------------------------
# G1: Regular layered graph
# Source -> 100,000 frontier vertices
# Each frontier vertex has exactly 8 outgoing edges.
# --------------------------------------------------
def regular_graph():
    rng = random.Random(SEED)
    frontier = 100_000
    degree = 8

    def edges():
        for v in range(1, frontier + 1):
            yield 0, v

        for u in range(1, frontier + 1):
            for _ in range(degree):
                yield u, rng.randrange(frontier + 1, N)

    return frontier + frontier * degree, edges()


# --------------------------------------------------
# G2: Random directed graph
# A random recursive tree guarantees reachability.
# Additional random edges create a denser graph.
# --------------------------------------------------
def random_graph():
    rng = random.Random(SEED)
    m = 5_000_000
    extra = m - (N - 1)

    def edges():
        # Reachability backbone
        for v in range(1, N):
            yield rng.randrange(v), v

        # Random directed edges
        for _ in range(extra):
            u = rng.randrange(N)
            yield u, random_target(rng, u, N)

    return m, edges()


# --------------------------------------------------
# G3: Single-hub graph
# One frontier vertex has 200,000 outgoing edges.
# Other frontier vertices have only 2 each.
# --------------------------------------------------
def single_hub_graph():
    rng = random.Random(SEED)
    frontier = 100_000
    hub = 1
    hub_degree = 200_000
    other_degree = 2

    def edges():
        for v in range(1, frontier + 1):
            yield 0, v

        for _ in range(hub_degree):
            yield hub, rng.randrange(frontier + 1, N)

        for u in range(2, frontier + 1):
            for _ in range(other_degree):
                yield u, rng.randrange(frontier + 1, N)

    m = frontier + hub_degree + (frontier - 1) * other_degree
    return m, edges()


# --------------------------------------------------
# G4: Bimodal graph
# 10 high-degree vertices and 99,990 low-degree
# vertices. Tests degree imbalance across many vertices.
# --------------------------------------------------
def bimodal_graph():
    rng = random.Random(SEED)
    frontier = 100_000
    hubs = 10
    hub_degree = 100_000
    normal_degree = 10

    def edges():
        for v in range(1, frontier + 1):
            yield 0, v

        for u in range(1, hubs + 1):
            for _ in range(hub_degree):
                yield u, rng.randrange(frontier + 1, N)

        for u in range(hubs + 1, frontier + 1):
            for _ in range(normal_degree):
                yield u, rng.randrange(frontier + 1, N)

    m = (
        frontier
        + hubs * hub_degree
        + (frontier - hubs) * normal_degree
    )
    return m, edges()


# --------------------------------------------------
# G5: Community graph
# 10 communities, each with 100,000 vertices.
# Most additional edges stay within the same community.
# The recursive-tree backbone guarantees reachability.
# --------------------------------------------------
def community_graph():
    rng = random.Random(SEED)
    communities = 10
    community_size = N // communities
    m = 3_000_000
    extra = m - (N - 1)

    def edges():
        # Reachability backbone
        for v in range(1, N):
            yield rng.randrange(v), v

        # Mostly intra-community edges
        for _ in range(extra):
            u = rng.randrange(N)
            community = u // community_size

            if rng.random() < 0.9:
                start = community * community_size
                v = rng.randrange(start, start + community_size)
            else:
                v = rng.randrange(N)

            if v == u:
                v = (v + 1) % N

            yield u, v

    return m, edges()


# --------------------------------------------------
# G6: 2D grid graph
# 1000 x 1000 vertices.
# Edges point right and down.
# All vertices are reachable from vertex 0.
# --------------------------------------------------
def grid_graph():
    side = 1000
    n = side * side
    m = 2 * side * (side - 1)

    def edges():
        for r in range(side):
            for c in range(side):
                u = r * side + c

                if c + 1 < side:
                    yield u, u + 1

                if r + 1 < side:
                    yield u, u + side

    return m, edges()


if __name__ == "__main__":
    cases = [
        ("G1_regular.txt", regular_graph),
        ("G2_random.txt", random_graph),
        ("G3_single_hub.txt", single_hub_graph),
        ("G4_bimodal.txt", bimodal_graph),
        ("G5_community.txt", community_graph),
        ("G6_grid.txt", grid_graph),
    ]

    for filename, generator in cases:
        m, edge_generator = generator()
        write_graph(filename, N, m, edge_generator)

    print("\nAll graph datasets generated!")

