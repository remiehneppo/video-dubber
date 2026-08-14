from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dubber.core.enums import StageStatus
from dubber.core.io import read_json, write_json_atomic
from dubber.orchestrator.artifact_manifest import sha256_file


@dataclass(frozen=True)
class SegmentCheckpoint:
    segment_id: str
    status: StageStatus
    artifact: str | None = None
    sha256: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        data: dict[str, object] = {
            "segment_id": self.segment_id,
            "status": self.status.value,
        }
        if self.artifact is not None:
            data["artifact"] = self.artifact
        if self.sha256 is not None:
            data["sha256"] = self.sha256
        if self.error is not None:
            data["error"] = self.error
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SegmentCheckpoint:
        return cls(
            segment_id=str(data["segment_id"]),
            status=StageStatus(str(data["status"])),
            artifact=str(data["artifact"]) if data.get("artifact") is not None else None,
            sha256=str(data["sha256"]) if data.get("sha256") is not None else None,
            error=str(data["error"]) if data.get("error") is not None else None,
        )


class SegmentCheckpointStore:
    def __init__(
        self,
        path: Path,
        stage: str,
        segments: dict[str, SegmentCheckpoint],
        *,
        planner_version: str | None = None,
        input_checksum: str | None = None,
        semantic_unit_checksum: str | None = None,
    ) -> None:
        self.path = path
        self.stage = stage
        self.segments = segments
        self.planner_version = planner_version
        self.input_checksum = input_checksum
        self.semantic_unit_checksum = semantic_unit_checksum

    @classmethod
    def create(
        cls, path: Path, *, stage: str, segment_ids: list[str],
        planner_version: str | None = None, input_checksum: str | None = None,
        semantic_unit_checksum: str | None = None,
    ) -> SegmentCheckpointStore:
        return cls(
            path=path,
            stage=stage,
            segments={
                segment_id: SegmentCheckpoint(segment_id=segment_id, status=StageStatus.PENDING)
                for segment_id in segment_ids
            }, planner_version=planner_version, input_checksum=input_checksum,
            semantic_unit_checksum=semantic_unit_checksum,
        )

    @classmethod
    def load_or_create(
        cls, path: Path, *, stage: str, segment_ids: list[str],
        planner_version: str | None = None, input_checksum: str | None = None,
        semantic_unit_checksum: str | None = None,
    ) -> SegmentCheckpointStore:
        """Load compatible progress and add/remove units to match the current input."""
        if not path.exists():
            return cls.create(
                path, stage=stage, segment_ids=segment_ids, planner_version=planner_version,
                input_checksum=input_checksum, semantic_unit_checksum=semantic_unit_checksum,
            )
        existing = cls.load(path)
        expected_metadata = (planner_version, input_checksum, semantic_unit_checksum)
        existing_metadata = (
            existing.planner_version, existing.input_checksum, existing.semantic_unit_checksum,
        )
        if existing.stage != stage or (
            any(value is not None for value in expected_metadata)
            and existing_metadata != expected_metadata
        ):
            return cls.create(
                path, stage=stage, segment_ids=segment_ids, planner_version=planner_version,
                input_checksum=input_checksum, semantic_unit_checksum=semantic_unit_checksum,
            )
        return cls(
            path=path,
            stage=stage,
            segments={
                segment_id: existing.segments.get(
                    segment_id,
                    SegmentCheckpoint(segment_id=segment_id, status=StageStatus.PENDING),
                )
                for segment_id in segment_ids
            }, planner_version=planner_version, input_checksum=input_checksum,
            semantic_unit_checksum=semantic_unit_checksum,
        )

    def invalidate_missing_artifacts(self, root: Path) -> None:
        for segment_id, checkpoint in list(self.segments.items()):
            if checkpoint.status != StageStatus.COMPLETED:
                continue
            if checkpoint.artifact is None:
                self.mark(segment_id, StageStatus.PENDING)
                continue
            path = root / checkpoint.artifact
            if (
                not path.exists()
                or not path.is_file()
                or (checkpoint.sha256 is not None and sha256_file(path) != checkpoint.sha256)
            ):
                self.mark(segment_id, StageStatus.PENDING)

    @classmethod
    def load(cls, path: Path) -> SegmentCheckpointStore:
        data = read_json(path)
        return cls(
            path=path,
            stage=str(data["stage"]),
            segments={
                str(item["segment_id"]): SegmentCheckpoint.from_dict(item)
                for item in data.get("segments", [])
            },
            planner_version=str(data["planner_version"]) if data.get("planner_version") is not None else None,
            input_checksum=str(data["input_checksum"]) if data.get("input_checksum") is not None else None,
            semantic_unit_checksum=(
                str(data["semantic_unit_checksum"])
                if data.get("semantic_unit_checksum") is not None else None
            ),
        )

    @property
    def done_count(self) -> int:
        return sum(1 for segment in self.segments.values() if segment.status == StageStatus.COMPLETED)

    @property
    def total_count(self) -> int:
        return len(self.segments)

    def incomplete_segment_ids(self) -> list[str]:
        return [
            segment.segment_id
            for segment in self.segments.values()
            if segment.status != StageStatus.COMPLETED
        ]

    def mark(
        self,
        segment_id: str,
        status: StageStatus,
        *,
        artifact: str | None = None,
        error: str | None = None,
    ) -> None:
        if segment_id not in self.segments:
            raise KeyError(f"Unknown segment_id: {segment_id}")
        checksum = None
        if artifact is not None:
            artifact_path = self.path.parent.parent / artifact
            if artifact_path.is_file():
                checksum = sha256_file(artifact_path)
        self.segments[segment_id] = SegmentCheckpoint(
            segment_id=segment_id,
            status=status,
            artifact=artifact,
            sha256=checksum,
            error=error,
        )

    def save(self) -> None:
        write_json_atomic(
            self.path,
            {
                "schema_version": "2.0",
                "stage": self.stage,
                "planner_version": self.planner_version,
                "input_checksum": self.input_checksum,
                "semantic_unit_checksum": self.semantic_unit_checksum,
                "done": self.done_count,
                "total": self.total_count,
                "segments": [segment.to_dict() for segment in self.segments.values()],
            },
        )
