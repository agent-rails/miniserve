import json
import os
from pathlib import Path
from types import TracebackType
from typing import Self


class RecordWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._sink = path.open("a")

    def write(self, kind: str, **fields: object) -> None:
        self._sink.write(json.dumps({"kind": kind, **fields}, sort_keys=True) + "\n")
        self._sink.flush()
        os.fsync(self._sink.fileno())

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self._sink.close()


def read_records(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{number} is not a complete JSON record") from error
    return records
