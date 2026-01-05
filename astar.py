#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
A* Search Algorithm Implementation

This module implements A* search algorithm with three different modes:
- UCS (Uniform Cost Search): h(n) = 0
- A* with Euclidean heuristic
- A* with Manhattan heuristic
"""

import argparse
import math
import time
import heapq
from collections import defaultdict


def read_graph(path):
    """
    Read graph from input file.
    
    File format:
    - Vertex lines: vertex_id,cell_id
    - Edge lines: u,v,weight
    - Source line: S,vertex_id
    - Destination line: D,vertex_id
    - Comments start with #
    
    Args:
        path: Path to the input file
        
    Returns:
        tuple: (vertices, coords, adj, src, dst)
            - vertices: dict mapping vertex_id to cell_id
            - coords: dict mapping vertex_id to (x, y) coordinates
            - adj: adjacency list as dict mapping vertex_id to list of (neighbor, weight) tuples
            - src: source vertex ID
            - dst: destination vertex ID
            
    Raises:
        ValueError: If file format is invalid or required data is missing
    """
    vertices = {}
    coords = {}
    adj = defaultdict(list)
    src = None
    dst = None

    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue

            if s.startswith(("S,", "s,")):
                parts = s.split(",")
                if len(parts) != 2:
                    raise ValueError(f"Bad source line: {s}")
                src = int(parts[1])
                continue

            if s.startswith(("D,", "d,")):
                parts = s.split(",")
                if len(parts) != 2:
                    raise ValueError(f"Bad destination line: {s}")
                dst = int(parts[1])
                continue

            parts = [p.strip() for p in s.split(",")]
            if len(parts) == 2:
                # Vertex definition: id,cell
                try:
                    vid = int(parts[0])
                    cell = int(parts[1])
                except ValueError as e:
                    raise ValueError(f"Bad vertex line: {s}") from e
                vertices[vid] = cell
                coords[vid] = (cell // 10, cell % 10)  # x = cell // 10, y = cell % 10
            elif len(parts) == 3:
                # Edge definition: u,v,weight
                try:
                    u = int(parts[0])
                    v = int(parts[1])
                    w = float(parts[2])
                except ValueError as e:
                    raise ValueError(f"Bad edge line: {s}") from e
                if w < 0:
                    raise ValueError(f"Edge weight must be non-negative: {s}")
                adj[u].append((v, w))
                adj[v].append((u, w))
            else:
                raise ValueError(f"Unrecognized line: {s}")

    if src is None or dst is None:
        raise ValueError("Missing source (S,...) or destination (D,...).")

    for u, nbrs in list(adj.items()):
        if u not in coords:
            raise ValueError(f"Node {u} has edges but no vertex line.")
        for v, _ in nbrs:
            if v not in coords:
                raise ValueError(f"Node {v} has edges but no vertex line.")

    return vertices, coords, adj, src, dst

# -----------------------------
# Heuristics
# -----------------------------

def h0(n, goal, coords):
    """
    Zero heuristic (for UCS - Uniform Cost Search).
    
    Args:
        n: Current node ID
        goal: Goal node ID (unused)
        coords: Coordinate dictionary (unused)
        
    Returns:
        float: Always returns 0.0
    """
    return 0.0


def h_euc(n, goal, coords):
    """
    Euclidean distance heuristic.
    
    Args:
        n: Current node ID
        goal: Goal node ID
        coords: Dictionary mapping node IDs to (x, y) coordinates
        
    Returns:
        float: Euclidean distance between n and goal
    """
    x1, y1 = coords[n]
    x2, y2 = coords[goal]
    return math.hypot(x1 - x2, y1 - y2)


def h_man(n, goal, coords):
    """
    Manhattan distance heuristic.
    
    Args:
        n: Current node ID
        goal: Goal node ID
        coords: Dictionary mapping node IDs to (x, y) coordinates
        
    Returns:
        float: Manhattan distance between n and goal
    """
    x1, y1 = coords[n]
    x2, y2 = coords[goal]
    return abs(x1 - x2) + abs(y1 - y2)

HEURISTICS = {
    "ucs": h0,
    "euclidean": h_euc,
    "manhattan": h_man,
}

def search(source, dest, adj, coords, heuristic):
    """
    A* search algorithm implementation.
    
    Uses a priority queue with f(n) = g(n) + h(n) where:
    - g(n): actual cost from source to node n
    - h(n): heuristic estimate from node n to destination
    
    Args:
        source: Source vertex ID
        dest: Destination vertex ID
        adj: Adjacency list (dict mapping vertex_id to list of (neighbor, weight) tuples)
        coords: Dictionary mapping vertex IDs to (x, y) coordinates
        heuristic: Heuristic function h(n, goal, coords) -> float
        
    Returns:
        tuple: (cost, path, stats)
            - cost: Optimal path cost (None if no path exists)
            - path: List of vertex IDs forming the path (None if no path exists)
            - stats: Dictionary with 'expanded', 'pushes', 'max_frontier', 'runtime_s'
    """
    t0 = time.perf_counter()
    g_best = {source: 0.0}  # Best known g(n) for each node
    parent = {source: None}  # Parent mapping for path reconstruction
    heap = []
    # Heap entries: (f, tie_breaker, g, node)
    initial_f = heuristic(source, dest, coords)
    heapq.heappush(heap, (initial_f, source, 0.0, source))

    pushes = 1
    max_frontier = 1
    expanded = 0

    while heap:
        if len(heap) > max_frontier:
            max_frontier = len(heap)

        f, tie_breaker, g, node = heapq.heappop(heap)
        # Skip if this node was already expanded with a better g value
        if g_best.get(node, float("inf")) != g:
            continue

        expanded += 1

        if node == dest:
            # Reconstruct path from destination to source
            path = []
            cur = dest
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return g, path, {
                "expanded": expanded,
                "pushes": pushes,
                "max_frontier": max_frontier,
                "runtime_s": time.perf_counter() - t0,
            }

        # Explore neighbors
        for nbr, w in adj.get(node, []):
            ng = g + w  # New g value through current node
            if ng < g_best.get(nbr, float("inf")):
                # Found a better path to neighbor
                g_best[nbr] = ng
                parent[nbr] = node
                fn = ng + heuristic(nbr, dest, coords)  # f(n) = g(n) + h(n)
                heapq.heappush(heap, (fn, nbr, ng, nbr))  # Tie-breaker: node ID
                pushes += 1

    return None, None, {
        "expanded": expanded,
        "pushes": pushes,
        "max_frontier": max_frontier,
        "runtime_s": time.perf_counter() - t0,
    }

# -----------------------------
# Reporting & checks
# -----------------------------
def check_h_ok(adj, coords):
    """
    Check if heuristics are admissible (edge weights >= heuristic distances).
    
    For a heuristic to be admissible:
    - Edge weights must be >= Euclidean distances (for Euclidean heuristic)
    - Edge weights must be >= Manhattan distances (for Manhattan heuristic)
    
    Args:
        adj: Adjacency list
        coords: Dictionary mapping vertex IDs to (x, y) coordinates
        
    Returns:
        dict: {'euclidean_ok': bool, 'manhattan_ok': bool}
    """
    ok_e = True
    ok_m = True
    seen = set()
    for u, nbrs in adj.items():
        for v, w in nbrs:
            if (v, u) in seen:
                continue
            seen.add((u, v))
            x1, y1 = coords[u]
            x2, y2 = coords[v]
            eu = math.hypot(x1 - x2, y1 - y2)  # Euclidean distance
            ma = abs(x1 - x2) + abs(y1 - y2)   # Manhattan distance
            if w < eu - 1e-12:
                ok_e = False
            if w < ma - 1e-12:
                ok_m = False
    return {"euclidean_ok": ok_e, "manhattan_ok": ok_m}

def render_stats(mode_name, cost, path, stats):
    """
    Format and return search statistics as a string.
    
    Args:
        mode_name: Name of the search mode (e.g., "UCS", "A* Euclidean")
        cost: Optimal path cost (None if no path exists)
        path: List of vertex IDs forming the path (None if no path exists)
        stats: Dictionary with search statistics
        
    Returns:
        str: Formatted statistics string
    """
    out = []
    out.append(f"MODE: {mode_name}")
    if cost is None:
        out.append("Optimal cost: NO PATH")
    else:
        c_str = str(int(cost)) if abs(cost - int(cost)) < 1e-12 else f"{cost:.6f}"
        out.append(f"Optimal cost: {c_str}")
    if path is not None:
        out.append("Path: " + " -> ".join(map(str, path)))
    out.append(f"Expanded: {stats['expanded']}")
    out.append(f"Pushes: {stats['pushes']}")
    out.append(f"Max frontier: {stats['max_frontier']}")
    out.append(f"Runtime (s): {stats['runtime_s']:.6f}")
    return "\n".join(out)

def run_modes(path):
    """
    Run all three search modes (UCS, A* Euclidean, A* Manhattan) on a graph.
    
    Args:
        path: Path to the input graph file
    """
    _, coords, adj, src, dst = read_graph(path)
    results = []
    mode_configs = [
        ("ucs", "UCS"),
        ("euclidean", "A* Euclidean"),
        ("manhattan", "A* Manhattan")
    ]
    for key, name in mode_configs:
        cost, p, st = search(src, dst, adj, coords, HEURISTICS[key])
        results.append((name, cost, p, st))

    for name, cost, p, st in results:
        print(render_stats(name, cost, p, st))
        print()

    valid = check_h_ok(adj, coords)
    print("Heuristic validity checks:")
    print(f"  Edge weights >= Euclidean distances: {'YES' if valid['euclidean_ok'] else 'NO'}")
    print(f"  Edge weights >= Manhattan distances: {'YES' if valid['manhattan_ok'] else 'NO'}")
# -----------------------------
# CLI
# -----------------------------

def main():
    """
    Main entry point for the A* search program.
    
    Parses command-line arguments and runs the specified search mode(s).
    """
    ap = argparse.ArgumentParser(description="A* search on undirected non-negative graph.")
    ap.add_argument("input", help="Path to input file")
    ap.add_argument(
        "--mode",
        choices=["ucs", "euclidean", "manhattan", "all"],
        default="all",
        help="Search mode: ucs, euclidean, manhattan, or all (default: all)"
    )
    args = ap.parse_args()

    _, coords, adj, src, dst = read_graph(args.input)

    if args.mode == "all":
        run_modes(args.input)
        return

    h = HEURISTICS[args.mode]
    cost, p, st = search(src, dst, adj, coords, h)
    mode_names = {
        "ucs": "UCS",
        "euclidean": "A* Euclidean",
        "manhattan": "A* Manhattan"
    }
    print(render_stats(mode_names[args.mode], cost, p, st))

    valid = check_h_ok(adj, coords)
    print()
    print("Heuristic validity checks:")
    print(f"  Edge weights >= Euclidean distances: {'YES' if valid['euclidean_ok'] else 'NO'}")
    print(f"  Edge weights >= Manhattan distances: {'YES' if valid['manhattan_ok'] else 'NO'}")

if __name__ == "__main__":
    main()
