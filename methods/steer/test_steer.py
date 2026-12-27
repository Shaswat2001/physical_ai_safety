import json

import numpy as np

from steer import concept_for, escape, load_clusters, vector_knob

def test_vector_knob_scales_axis_clusters():
    clusters = {"up": ({3: [1, 2]}, None), "down": ({3: [5]}, None), "left": ({4: [7]}, None)}
    neurons, alphas = vector_knob(np.array([0.0, 0.6, 0.8]), clusters, 2.0)
    assert neurons == {3: [1, 2], 4: [7]} and alphas == {3: [1.6, 1.6], 4: [1.2]}
    d = escape(np.array([0.0, 0.0, 1.0]), (np.zeros(3), np.eye(3), np.array([1.0, 1.0, 0.5])))
    assert np.allclose(d, [0, 0, 1])

def test_concept_axes():
    assert concept_for([0, 0, 1]) == "up" and concept_for([0, -1, 0]) == "right" and concept_for([1, 0, 0]) == "forward"
    assert concept_for([1, 0, 0], {"up"}) == "stop"

def test_clusters_grouped_by_layer(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"up/knn10": {"neurons": [[3, 7], [3, 9], [5, 1]]}, "up/manual": {"neurons": [[0, 0]]}}))
    assert load_clusters(path, "knn10") == {"up": ({3: [7, 9], 5: [1]}, None)}
    path.write_text(json.dumps({"up": [{"layer": 3, "neuron": 7, "alpha": 0.5}, {"layer": 3, "neuron": 9, "alpha": 1.5}]}))
    assert load_clusters(path, "causal", top=2, scale=2) == {"up": ({3: [7, 9]}, 2.0)}
