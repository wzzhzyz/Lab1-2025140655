import os
import random
import re
import sys
import heapq
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


Word = str
Edge = Tuple[Word, Word]


@dataclass
class DirectedWeightedGraph:
    out_adj: Dict[Word, Dict[Word, int]] = field(default_factory=dict)
    in_adj: Dict[Word, Dict[Word, int]] = field(default_factory=dict)
    nodes: Set[Word] = field(default_factory=set)
    token_count: int = 0

    def add_node(self, word: Word) -> None:
        if word not in self.nodes:
            self.nodes.add(word)
            self.out_adj.setdefault(word, {})
            self.in_adj.setdefault(word, {})

    def add_transition(self, src: Word, dst: Word) -> None:
        self.add_node(src)
        self.add_node(dst)
        self.out_adj[src][dst] = self.out_adj[src].get(dst, 0) + 1
        self.in_adj[dst][src] = self.in_adj[dst].get(src, 0) + 1

    @property
    def edge_count(self) -> int:
        return sum(len(v) for v in self.out_adj.values())

    @property
    def total_transitions(self) -> int:
        if self.token_count <= 1:
            return 0
        return self.token_count - 1


CURRENT_GRAPH: Optional[DirectedWeightedGraph] = None
RNG = random.Random()


def normalize_tokens(text: str) -> List[str]:
    cleaned = re.sub(r"[^A-Za-z]+", " ", text)
    cleaned = cleaned.lower().strip()
    if not cleaned:
        return []
    return cleaned.split()


def build_graph_from_file(file_path: str) -> DirectedWeightedGraph:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    tokens = normalize_tokens(text)
    graph = DirectedWeightedGraph(token_count=len(tokens))

    if not tokens:
        return graph

    for tok in tokens:
        graph.add_node(tok)

    for i in range(len(tokens) - 1):
        graph.add_transition(tokens[i], tokens[i + 1])

    return graph


def _ensure_graph() -> DirectedWeightedGraph:
    if CURRENT_GRAPH is None:
        raise RuntimeError("Graph not initialized. Please load input text first.")
    return CURRENT_GRAPH


def _bridges(word1: str, word2: str, graph: DirectedWeightedGraph) -> List[str]:
    if word1 not in graph.nodes or word2 not in graph.nodes:
        return []

    bridges: List[str] = []
    for mid in graph.out_adj.get(word1, {}):
        if word2 in graph.out_adj.get(mid, {}):
            bridges.append(mid)
    return bridges


def _format_bridge_result(word1: str, word2: str, bridges: List[str], graph: DirectedWeightedGraph) -> str:
    if word1 not in graph.nodes or word2 not in graph.nodes:
        return f"No {word1} or {word2} in the graph!"

    if not bridges:
        return f"No bridge words from {word1} to {word2}!"

    if len(bridges) == 1:
        return f"The bridge words from {word1} to {word2} are: {bridges[0]}."

    body = ", ".join(bridges[:-1]) + f", and {bridges[-1]}"
    return f"The bridge words from {word1} to {word2} are: {body}."


def _to_networkx_graph(graph: DirectedWeightedGraph):
    import networkx as nx

    nx_g = nx.DiGraph()
    for node in sorted(graph.nodes):
        nx_g.add_node(node)

    for src in graph.out_adj:
        for dst, w in graph.out_adj[src].items():
            nx_g.add_edge(src, dst, weight=w)

    return nx_g


def _select_focus_nodes(graph: DirectedWeightedGraph, max_nodes: int) -> Set[str]:
    scored: List[Tuple[int, str]] = []
    for node in graph.nodes:
        out_deg = len(graph.out_adj.get(node, {}))
        in_deg = len(graph.in_adj.get(node, {}))
        out_w = sum(graph.out_adj.get(node, {}).values())
        in_w = sum(graph.in_adj.get(node, {}).values())
        score = (out_deg + in_deg) * 3 + out_w + in_w
        scored.append((score, node))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return {node for _, node in scored[:max_nodes]}


def _build_focus_view(graph: DirectedWeightedGraph, max_nodes: int = 140, max_edges: int = 260) -> Tuple[DirectedWeightedGraph, str]:
    if len(graph.nodes) <= max_nodes and graph.edge_count <= max_edges:
        return graph, ""

    focus_nodes = _select_focus_nodes(graph, max_nodes=max_nodes)
    edges: List[Tuple[int, str, str]] = []
    for u in focus_nodes:
        for v, w in graph.out_adj.get(u, {}).items():
            if v in focus_nodes:
                edges.append((w, u, v))

    edges.sort(key=lambda x: (-x[0], x[1], x[2]))
    kept = edges[:max_edges]

    sub = DirectedWeightedGraph()
    for _, u, v in kept:
        sub.add_node(u)
        sub.add_node(v)
    for w, u, v in kept:
        sub.out_adj[u][v] = w
        sub.in_adj[v][u] = w

    sub.token_count = graph.token_count
    msg = (
        f"Large graph detected (nodes={len(graph.nodes)}, edges={graph.edge_count}). "
        f"Rendered focus subgraph (nodes={len(sub.nodes)}, edges={sub.edge_count}) for readability."
    )
    return sub, msg


def _layered_layout(nx_g, root: Optional[str] = None) -> Dict[str, Tuple[float, float]]:
    nodes = list(nx_g.nodes())
    if not nodes:
        return {}

    if root is None or root not in nx_g:
        root = nodes[0]

    level: Dict[str, int] = {root: 0}
    q = deque([root])

    while q:
        u = q.popleft()
        for v in nx_g.successors(u):
            if v not in level:
                level[v] = level[u] + 1
                q.append(v)

    max_level = max(level.values()) if level else 0
    for n in nodes:
        if n not in level:
            max_level += 1
            level[n] = max_level

    layers: Dict[int, List[str]] = defaultdict(list)
    for n, l in level.items():
        layers[l].append(n)

    x_spacing = 4.0
    y_spacing = 2.8
    pos: Dict[str, Tuple[float, float]] = {}
    for l in sorted(layers):
        row = sorted(layers[l])
        for i, n in enumerate(row):
            x = (i - (len(row) - 1) / 2.0) * x_spacing
            y = -float(l) * y_spacing
            pos[n] = (x, y)

    return pos


def _limit_graph_size(nx_g, root: Optional[str], highlight_path: Optional[List[str]], max_nodes: int = 260):
    import networkx as nx

    if nx_g.number_of_nodes() <= max_nodes:
        return nx_g, ""

    keep: Set[str] = set()
    if highlight_path:
        keep.update(highlight_path)

    if root is None or root not in nx_g:
        root = max(nx_g.nodes(), key=lambda n: (nx_g.out_degree(n), nx_g.in_degree(n)))

    q = deque([root])
    keep.add(root)
    while q and len(keep) < max_nodes:
        u = q.popleft()
        neigh = list(nx_g.successors(u)) + list(nx_g.predecessors(u))
        neigh.sort(key=lambda n: (nx_g.out_degree(n) + nx_g.in_degree(n)), reverse=True)
        for v in neigh:
            if v not in keep:
                keep.add(v)
                q.append(v)
                if len(keep) >= max_nodes:
                    break

    sub = nx_g.subgraph(keep).copy()
    msg = (
        f"Graph is large (nodes={nx_g.number_of_nodes()}, edges={nx_g.number_of_edges()}). "
        f"Rendered a readable subgraph (nodes={sub.number_of_nodes()}, edges={sub.number_of_edges()})."
    )
    return sub, msg


def _render_graph(graph: DirectedWeightedGraph, output_base: str, highlight_path: Optional[List[str]] = None) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import networkx as nx
    except ModuleNotFoundError:
        return "NetworkX/Matplotlib is unavailable. Please install requirements.txt first."

    output_dir = os.path.dirname(output_base)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    nx_g = _to_networkx_graph(graph)
    if nx_g.number_of_nodes() == 0:
        return "Graph is empty, no image generated."

    root = highlight_path[0] if highlight_path else None
    nx_g, trim_msg = _limit_graph_size(nx_g, root=root, highlight_path=highlight_path)
    if root not in nx_g:
        root = None
    pos = _layered_layout(nx_g, root=root)

    xs = [xy[0] for xy in pos.values()]
    ys = [xy[1] for xy in pos.values()]
    span_x = (max(xs) - min(xs)) if xs else 10.0
    span_y = (max(ys) - min(ys)) if ys else 10.0
    fig_w = max(16.0, min(42.0, span_x * 0.7 + 6.0))
    fig_h = max(10.0, min(30.0, span_y * 0.65 + 6.0))

    highlight_edges: Set[Tuple[str, str]] = set()
    if highlight_path and len(highlight_path) > 1:
        for i in range(len(highlight_path) - 1):
            highlight_edges.add((highlight_path[i], highlight_path[i + 1]))

    normal_edges = [(u, v) for u, v in nx_g.edges() if (u, v) not in highlight_edges]
    strong_edges = [(u, v) for u, v in nx_g.edges() if (u, v) in highlight_edges]

    plt.figure(figsize=(fig_w, fig_h))
    nx.draw_networkx_nodes(
        nx_g,
        pos,
        node_size=2200,
        node_color="white",
        edgecolors="black",
        linewidths=1.8,
    )
    nx.draw_networkx_labels(nx_g, pos, font_size=12, font_color="black")

    if normal_edges:
        nx.draw_networkx_edges(
            nx_g,
            pos,
            edgelist=normal_edges,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=34,
            width=2.0,
            edge_color="black",
            connectionstyle="arc3,rad=0.12",
            min_source_margin=18,
            min_target_margin=22,
        )

    if strong_edges:
        nx.draw_networkx_edges(
            nx_g,
            pos,
            edgelist=strong_edges,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=38,
            width=3.2,
            edge_color="red",
            connectionstyle="arc3,rad=0.12",
            min_source_margin=18,
            min_target_margin=22,
        )

    edge_labels = {(u, v): d.get("weight", 1) for u, v, d in nx_g.edges(data=True)}
    nx.draw_networkx_edge_labels(
        nx_g,
        pos,
        edge_labels=edge_labels,
        font_size=11,
        label_pos=0.58,
        rotate=False,
        bbox={"alpha": 0.75, "facecolor": "white", "edgecolor": "none", "pad": 0.2},
    )

    plt.axis("off")
    plt.tight_layout()
    png_path = output_base + ".png"
    plt.savefig(png_path, dpi=200)
    plt.close()

    if trim_msg:
        return f"Graph image generated: {png_path}. {trim_msg}"
    return f"Graph image generated: {png_path}"


def showDirectedGraph(G: DirectedWeightedGraph, output_dir: str = "output") -> None:
    print("\n=== Directed Graph (Adjacency List) ===")
    if not G.nodes:
        print("Graph is empty.")
        return

    view_graph, focus_msg = _build_focus_view(G)

    shown = 0
    max_lines = 120
    for src in sorted(view_graph.out_adj):
        edges = view_graph.out_adj[src]
        if not edges:
            print(f"{src} -> (no outgoing edges)")
            shown += 1
            if shown >= max_lines:
                print("... adjacency output truncated ...")
                break
            continue
        parts = [f"{dst}({w})" for dst, w in sorted(edges.items())]
        print(f"{src} -> " + ", ".join(parts))
        shown += 1
        if shown >= max_lines:
            print("... adjacency output truncated ...")
            break

    output_base = os.path.join(output_dir, "directed_graph")
    msg = _render_graph(view_graph, output_base)
    if focus_msg:
        print(focus_msg)
    print(msg)


def queryBridgeWords(word1: str, word2: str) -> str:
    graph = _ensure_graph()
    w1 = normalize_tokens(word1)
    w2 = normalize_tokens(word2)
    if not w1 or not w2:
        return "Input words must be alphabetic."

    a = w1[0]
    b = w2[0]
    bridges = _bridges(a, b, graph)
    return _format_bridge_result(a, b, bridges, graph)


def generateNewText(inputText: str) -> str:
    graph = _ensure_graph()
    tokens = normalize_tokens(inputText)
    if len(tokens) <= 1:
        return " ".join(tokens)

    out_tokens: List[str] = [tokens[0]]
    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        bridges = _bridges(a, b, graph)
        if bridges:
            out_tokens.append(RNG.choice(bridges))
        out_tokens.append(b)

    return " ".join(out_tokens)


def _dijkstra(graph: DirectedWeightedGraph, source: str) -> Tuple[Dict[str, float], Dict[str, Optional[str]]]:
    dist: Dict[str, float] = {node: float("inf") for node in graph.nodes}
    prev: Dict[str, Optional[str]] = {node: None for node in graph.nodes}
    dist[source] = 0.0
    pq: List[Tuple[float, str]] = [(0.0, source)]

    while pq:
        cur_d, u = heapq.heappop(pq)
        if cur_d > dist[u]:
            continue

        for v, w in graph.out_adj.get(u, {}).items():
            nd = cur_d + float(w)
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    return dist, prev


def _rebuild_path(prev: Dict[str, Optional[str]], source: str, target: str) -> List[str]:
    path: List[str] = []
    cur: Optional[str] = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    if not path or path[0] != source:
        return []
    return path


def _visualize_shortest_path(graph: DirectedWeightedGraph, path: List[str], output_dir: str = "output") -> str:
    output_base = os.path.join(output_dir, "shortest_path")
    return _render_graph(graph, output_base, highlight_path=path)


def calcShortestPath(word1: str, word2: str) -> str:
    graph = _ensure_graph()
    t1 = normalize_tokens(word1)
    t2 = normalize_tokens(word2)
    if not t1 or not t2:
        return "Input words must be alphabetic."

    src, dst = t1[0], t2[0]
    if src not in graph.nodes or dst not in graph.nodes:
        return f"No {src} or {dst} in the graph!"

    dist, prev = _dijkstra(graph, src)
    if dist[dst] == float("inf"):
        return f"No path from {src} to {dst}!"

    path = _rebuild_path(prev, src, dst)
    if not path:
        return f"No path from {src} to {dst}!"

    msg = _visualize_shortest_path(graph, path)
    path_str = "->".join(path)
    return f"Shortest path: {path_str}; length={dist[dst]:.0f}. {msg}"


def calc_all_shortest_paths_from(word: str) -> List[str]:
    graph = _ensure_graph()
    t = normalize_tokens(word)
    if not t:
        return ["Input word must be alphabetic."]

    src = t[0]
    if src not in graph.nodes:
        return [f"No {src} in the graph!"]

    dist, prev = _dijkstra(graph, src)
    results: List[str] = []
    for target in sorted(graph.nodes):
        if target == src:
            continue
        if dist[target] == float("inf"):
            results.append(f"{src} -> {target}: unreachable")
            continue
        path = _rebuild_path(prev, src, target)
        results.append(f"{src} -> {target}: {'->'.join(path)} (length={dist[target]:.0f})")
    return results


def _pagerank_scores(graph: DirectedWeightedGraph, d: float = 0.85, max_iter: int = 200, tol: float = 1e-10) -> Dict[str, float]:
    if not graph.nodes:
        return {}

    nodes = sorted(graph.nodes)
    n = len(nodes)
    pr = {node: 1.0 / n for node in nodes}

    out_weight_sum = {
        u: float(sum(graph.out_adj[u].values())) if graph.out_adj[u] else 0.0
        for u in nodes
    }

    for _ in range(max_iter):
        sink_sum = sum(pr[u] for u in nodes if out_weight_sum[u] == 0.0)
        new_pr: Dict[str, float] = {}

        for v in nodes:
            rank_from_incoming = 0.0
            for u, w_uv in graph.in_adj.get(v, {}).items():
                if out_weight_sum[u] > 0.0:
                    rank_from_incoming += pr[u] * (w_uv / out_weight_sum[u])

            new_pr[v] = (1.0 - d) / n + d * (sink_sum / n + rank_from_incoming)

        delta = sum(abs(new_pr[node] - pr[node]) for node in nodes)
        pr = new_pr
        if delta < tol:
            break

    return pr


def calPageRank(word: str) -> float:
    graph = _ensure_graph()
    t = normalize_tokens(word)
    if not t:
        return -1.0

    w = t[0]
    if w not in graph.nodes:
        return -1.0

    pr = _pagerank_scores(graph, d=0.85)
    return pr[w]


def _random_walk_core(graph: DirectedWeightedGraph, interactive: bool = False) -> str:
    if not graph.nodes:
        return ""

    current = RNG.choice(sorted(graph.nodes))
    walk_nodes = [current]
    visited_edges: Set[Edge] = set()

    while True:
        outgoing = graph.out_adj.get(current, {})
        if not outgoing:
            break

        next_nodes = list(outgoing.keys())
        weights = [outgoing[nxt] for nxt in next_nodes]
        nxt = RNG.choices(next_nodes, weights=weights, k=1)[0]

        e = (current, nxt)
        walk_nodes.append(nxt)

        if e in visited_edges:
            break
        visited_edges.add(e)
        current = nxt

        if interactive:
            cmd = input("Continue random walk? [Enter=continue / q=stop]: ").strip().lower()
            if cmd == "q":
                break

    result = " ".join(walk_nodes)
    output_path = os.path.join("output", "random_walk.txt")
    os.makedirs("output", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(result + "\n")

    return result


def randomWalk() -> str:
    graph = _ensure_graph()
    return _random_walk_core(graph, interactive=False)


def _print_graph_stats(graph: DirectedWeightedGraph) -> None:
    print("\n=== Graph Stats ===")
    print(f"Tokens: {graph.token_count}")
    print(f"Nodes: {len(graph.nodes)}")
    print(f"Unique Edges: {graph.edge_count}")
    print(f"Total Transitions: {graph.total_transitions}")


def _menu() -> None:
    print("\n========== MENU ==========")
    print("1. Show Directed Graph")
    print("2. Query Bridge Words")
    print("3. Generate New Text")
    print("4. Shortest Path (two words)")
    print("5. Shortest Paths from one word (optional)")
    print("6. PageRank")
    print("7. Random Walk")
    print("8. Exit")


def _normalize_input_path(path_text: str) -> str:
    # Allow users to paste quoted Windows paths directly.
    p = path_text.strip()
    if len(p) >= 2 and ((p[0] == '"' and p[-1] == '"') or (p[0] == "'" and p[-1] == "'")):
        p = p[1:-1].strip()
    return os.path.normpath(p)


def main(args: Optional[List[str]] = None) -> None:
    global CURRENT_GRAPH

    if args is None:
        args = sys.argv[1:]

    if args:
        file_path = _normalize_input_path(args[0])
    else:
        file_path = _normalize_input_path(input("Please enter input file path: "))

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    try:
        CURRENT_GRAPH = build_graph_from_file(file_path)
    except Exception as exc:
        print(f"Failed to build graph: {exc}")
        return

    _print_graph_stats(CURRENT_GRAPH)

    while True:
        _menu()
        choice = input("Choose an option: ").strip()

        if choice == "1":
            showDirectedGraph(CURRENT_GRAPH)

        elif choice == "2":
            word1 = input("word1: ").strip()
            word2 = input("word2: ").strip()
            print(queryBridgeWords(word1, word2))

        elif choice == "3":
            text = input("Input new text: ")
            print("Generated text:")
            print(generateNewText(text))

        elif choice == "4":
            word1 = input("source word: ").strip()
            word2 = input("target word: ").strip()
            print(calcShortestPath(word1, word2))

        elif choice == "5":
            word = input("source word: ").strip()
            lines = calc_all_shortest_paths_from(word)
            for line in lines:
                print(line)

        elif choice == "6":
            word = input("word: ").strip()
            score = calPageRank(word)
            if score < 0:
                print("Word not in graph or invalid input.")
            else:
                print(f"PageRank({normalize_tokens(word)[0]}) = {score:.6f}")

        elif choice == "7":
            if CURRENT_GRAPH is None:
                print("Graph not initialized.")
                continue
            mode = input("Interactive mode? [y/N]: ").strip().lower()
            interactive = mode == "y"
            path_text = _random_walk_core(CURRENT_GRAPH, interactive=interactive)
            print("Random walk result:")
            print(path_text)
            print("Saved to output/random_walk.txt")

        elif choice == "8":
            print("Bye.")
            break

        else:
            print("Invalid option.")


if __name__ == "__main__":
    main()
