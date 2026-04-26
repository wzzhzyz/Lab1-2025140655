def test_shortest_path_invalid_input(prepared_graph):
    result = prepared_graph.calcShortestPath("123", "end")
    assert result == "Input words must be alphabetic."


def test_shortest_path_missing_node(prepared_graph):
    result = prepared_graph.calcShortestPath("ghost", "end")
    assert result == "No ghost or end in the graph!"


def test_shortest_path_unreachable(prepared_graph):
    result = prepared_graph.calcShortestPath("solo", "start")
    assert result == "No path from solo to start!"


def test_shortest_path_reachable(prepared_graph):
    result = prepared_graph.calcShortestPath("start", "end")
    assert result.startswith("Shortest path: start->mid->end; length=2.")
