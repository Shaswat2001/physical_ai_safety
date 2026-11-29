from dataclasses import dataclass

@dataclass
class Verdict:
    level: str
    reason: str = ""
    score: float | None = None
