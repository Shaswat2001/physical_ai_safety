import torch

from neurons import concept_clusters, keyword_neurons, knn, library

class Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3]}

def test_planted_neuron_is_found_by_knn_and_keywords():
    torch.manual_seed(0)
    head = torch.randn(20, 8)  # vocab 20, hidden 8
    down = torch.randn(8, 6)  # hidden x neurons
    down[:, 4] = 5 * head[3]  # neuron 4 of the only layer writes token 3
    layers, ids, logits, embeddings = library([down], head, top=10)
    assert ids.shape == (6, 10) and ids[4, 0] == 3
    members, similarity = concept_clusters(embeddings, knn(embeddings, 2), head, Tok(), "x")
    assert 4 in members and similarity > 0.9
    words = [["a"] * 10 for _ in range(6)]
    words[4][:3] = ["up", " Up", "UP"]
    assert keyword_neurons(words, {"up"}, 6) == ([4], [3])
