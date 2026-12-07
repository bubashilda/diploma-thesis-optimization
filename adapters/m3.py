import json
from pathlib import Path
from collections.abc import Iterator

from tsa import Frequency, Series


class M3Adapter:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self) -> Iterator[Series]:
        records = json.loads(self.path.read_text(encoding="utf-8"))
        for key, row in records.items():
            frequency = Frequency(row["period"][0].lower())
            description = " ".join(row["description"])
            if frequency == Frequency.OTHER and row["type"] == ["FINANCE"]:
                for candidate in (Frequency.DAILY, Frequency.WEEKLY):
                    if description.lower().startswith(candidate.value + " "):
                        frequency = candidate
                        break
            history, test = row["x"], row.get("xx", [])
            if len(history) != row["n"][0] or len(test) != row["h"][0]:
                raise ValueError(f"Inconsistent M3 split lengths for {key}")
            yield Series(key, frequency, history, test=test, description=description)
