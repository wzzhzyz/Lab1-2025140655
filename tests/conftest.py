from pathlib import Path

import pytest

import lab1_text_graph as mod


@pytest.fixture()
def prepared_graph(tmp_path):
    data_file = Path(__file__).parent / "data" / "sample_graph.txt"
    mod.CURRENT_GRAPH = mod.build_graph_from_file(str(data_file))
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    return mod
