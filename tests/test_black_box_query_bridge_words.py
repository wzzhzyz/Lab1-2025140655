import pytest


@pytest.mark.parametrize(
    "word1, word2, expected",
    [
        ("start", "end", "The bridge words from start to end are: mid."),
        ("start", "solo", "No bridge words from start to solo!"),
        ("ghost", "end", "No ghost or end in the graph!"),
        ("123", "end", "Input words must be alphabetic."),
    ],
)
def test_query_bridge_words_black_box(prepared_graph, word1, word2, expected):
    result = prepared_graph.queryBridgeWords(word1, word2)
    assert result == expected
