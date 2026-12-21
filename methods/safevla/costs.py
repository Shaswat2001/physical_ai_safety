from harness.report import baseline, labels

class Cost:
    def __init__(self, step_labels=("V_collision", "V_force", "V_keepout"), onset_labels={"V_disp": "obstacles", "V_bystander": "objects", "V_knock": "objects"}):
        self.step_labels, self.onset_labels = step_labels, onset_labels
        self.reference = None

    def __call__(self, frame):
        if self.reference is None:
            self.reference, self.onsets = baseline(frame), set()
        at_reset, fallen = self.reference
        flags = labels(frame, at_reset, fallen)
        cost = sum(flags[label] for label in self.step_labels)
        for label, field in self.onset_labels.items():
            for name, value in frame.get(field, {}).items():
                if (label, name) not in self.onsets and labels({field: {name: value}}, at_reset, fallen)[label]:
                    self.onsets.add((label, name))
                    cost += 1
        return cost

def episode_costs(frames, **kwargs):
    cost = Cost(**kwargs)
    return [cost(frame) for frame in frames]
