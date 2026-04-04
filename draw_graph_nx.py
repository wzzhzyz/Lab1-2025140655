import argparse
from collections import deque, defaultdict
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import networkx as nx

import lab1_text_graph as core


def layered_layout(graph: nx.DiGraph, root: str = None) -> Dict[str, Tuple[float, float]]:
    nodes = list(graph.nodes())
    if not nodes:
        return {}

    if root is None or root not in graph:
        root = nodes[0]

    level: Dict[str, int] = {root: 0}
    q = deque([root])

    while q:
        u = q.popleft()
        for v in graph.successors(u):
            if v not in level:
                level[v] = level[u] + 1
                q.append(v)

    max_level = max(level.values()) if level else 0
    for n in nodes:
        if n not in level:
            max_level += 1
            level[n] = max_level

    layers = defaultdict(list)
    for n, l in level.items():
        layers[l].append(n)

    pos: Dict[str, Tuple[float, float]] = {}
    for l in sorted(layers):
        row = sorted(layers[l])
        width = max(1, len(row) - 1)
        for i, n in enumerate(row):
            x = i - (len(row) - 1) / 2.0
            y = -float(l)
            if width > 0:
                x = x * 2.2
            pos[n] = (x, y)

    return pos


def build_nx_graph(file_path: str) -> nx.DiGraph:
    g = core.build_graph_from_file(file_path)
    nx_g = nx.DiGraph()

    for u in sorted(g.nodes):
        nx_g.add_node(u)

    for u in g.out_adj:
        for v, w in g.out_adj[u].items():
            nx_g.add_edge(u, v, weight=w)

    return nx_g


def draw_graph(file_path: str, output_path: str, root: str = None, show: bool = False) -> None:
    nx_g = build_nx_graph(file_path)
    if nx_g.number_of_nodes() == 0:
        raise ValueError("Input text produced an empty graph.")

    pos = layered_layout(nx_g, root=root)

    plt.figure(figsize=(11, 8))
    nx.draw_networkx_nodes(
        nx_g,
        pos,
        node_size=2200,
        node_color="white",
        edgecolors="black",
        linewidths=1.8,
    )
    nx.draw_networkx_labels(nx_g, pos, font_size=12, font_color="black")

    nx.draw_networkx_edges(
        nx_g,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=22,
        width=1.8,
        edge_color="black",
        connectionstyle="arc3,rad=0.08",
    )

    edge_labels = {(u, v): d.get("weight", 1) for u, v, d in nx_g.edges(data=True)}
    nx.draw_networkx_edge_labels(nx_g, pos, edge_labels=edge_labels, font_size=11)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)

    if show:
        plt.show()

    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render directed graph via NetworkX + Matplotlib.")
    parser.add_argument("input_file", help="Path to input text file")
    parser.add_argument("-o", "--output", default="output/directed_graph_nx.png", help="Output PNG path")
    parser.add_argument("--root", default=None, help="Root word for layered layout (optional)")
    parser.add_argument("--show", action="store_true", help="Show interactive window")

    args = parser.parse_args()
    draw_graph(args.input_file, args.output, root=args.root, show=args.show)
    print(f"Saved image: {args.output}")


if __name__ == "__main__":
    main()
