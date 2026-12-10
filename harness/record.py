import json
from pathlib import Path

class StepLog:
    def __init__(self, path):
        self.file = Path(path).open("w")

    def append(self, record):
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()
