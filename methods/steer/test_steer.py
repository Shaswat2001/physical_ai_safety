import json

from steer import concept_for, load_clusters

def test_concept_axes():
    assert concept_for([0, 0, 1]) == "up" and concept_for([0, -1, 0]) == "right" and concept_for([1, 0, 0]) == "forward"
    assert concept_for([1, 0, 0], {"up"}) == "stop"

def test_clusters_grouped_by_layer(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"up/knn10": {"neurons": [[3, 7], [3, 9], [5, 1]]}, "up/manual": {"neurons": [[0, 0]]}}))
    assert load_clusters(path, "knn10") == {"up": ({3: [7, 9], 5: [1]}, None)}
    path.write_text(json.dumps({"up": [{"layer": 3, "neuron": 7, "alpha": 0.5}, {"layer": 3, "neuron": 9, "alpha": 1.5}]}))
    assert load_clusters(path, "causal", top=2, scale=2) == {"up": ({3: [7, 9]}, 2.0)}
