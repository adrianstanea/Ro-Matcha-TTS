"""Frozen speaker-to-id map of the R1-spk arm (research/collab/orch-a/10, ADR 0019 D2).

The ids are the positions of the sorted unique ``speaker`` values of the base training manifest, so
the map depends only on that manifest. An adaptation run keeps its base's map (read from the base
checkpoint) and appends the adaptation speaker as id ``len(speakers)``: the 17th embedding row,
initialised to the mean of the trained rows. The map and its sha256 go into the run identity and the
adapter state of every checkpoint, so a resume or an adaptation with another map is refused.

``SpeakerMap.build`` checks the cross-field rules against the run's config, passed as validation
context: ``n_spks`` must equal the number of base speakers and every validation speaker must be in
the map. No ``from __future__ import annotations``: Pydantic resolves the annotations at class creation.
"""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Self

import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

Speaker = Annotated[str, Field(min_length=1)]


class SpeakerMap(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    speakers: tuple[Speaker, ...] = Field(min_length=2, description="base training speakers; id = position")
    adapt_speaker: Speaker | None = Field(None, description="adaptation speaker: id len(speakers), the mean row")

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo) -> Self:
        if list(self.speakers) != sorted(set(self.speakers)):
            raise ValueError("speakers must be sorted and unique")
        if self.adapt_speaker in self.speakers:
            raise ValueError(f"adaptation speaker {self.adapt_speaker!r} is already in the base map")
        ctx = info.context or {}
        if "n_spks" in ctx and ctx["n_spks"] != len(self.speakers):
            raise ValueError(f"n_spks={ctx['n_spks']} but the training manifest has {len(self.speakers)} speakers")
        unknown = sorted(set(ctx.get("val_speakers", ())) - self.index.keys())
        if unknown:
            raise ValueError(f"{len(unknown)} validation speaker(s) not in the speaker map")
        return self

    @classmethod
    def build(
        cls,
        train_speakers: Iterable[str],
        *,
        n_spks: int,
        val_speakers: Iterable[str] = (),
        adapt_speaker: str | None = None,
    ) -> "SpeakerMap":
        """From the speaker column of the base training rows (any order, repeats allowed)."""
        return cls.model_validate(
            {"speakers": sorted(set(train_speakers)), "adapt_speaker": adapt_speaker},
            context={"n_spks": n_spks, "val_speakers": tuple(val_speakers)},
        )

    @property
    def index(self) -> dict[str, int]:
        ids = {s: i for i, s in enumerate(self.speakers)}
        if self.adapt_speaker is not None:
            ids[self.adapt_speaker] = len(self.speakers)
        return ids

    @property
    def n_rows(self) -> int:
        """Rows of the speaker embedding: one per base speaker, plus the mean row when adapting."""
        return len(self.speakers) + (self.adapt_speaker is not None)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.index, sort_keys=True).encode()).hexdigest()

    def state(self) -> dict:
        """weights_only-loadable form stored in checkpoints and exports."""
        return {"speaker_map": self.model_dump(mode="json"), "speaker_map_sha256": self.sha256}

    @classmethod
    def from_checkpoint(cls, state: dict) -> "SpeakerMap | None":
        """The map a checkpoint records: top level in exports, the adapter state in engine checkpoints."""
        found = state.get("speaker_map") or (state.get("adapter") or {}).get("speaker_map")
        return cls.model_validate(found) if found else None

    def with_mean_row(self, weights: dict, key: str = "spk_emb.weight") -> dict:
        """Base weights for this adaptation map: the adaptation speaker's row appended to the base's
        speaker embedding, set to the mean of the trained rows (research/collab/orch-a/10)."""
        rows = weights[key]
        if self.adapt_speaker is None or rows.shape[0] != len(self.speakers):
            raise ValueError(f"need an adaptation map over the base's {rows.shape[0]} rows, got {self.n_rows}")
        return weights | {key: torch.cat([rows, rows.mean(0, keepdim=True)])}


def manifest_speakers(path: str) -> list[str]:
    """The ``speaker`` column of a JSONL manifest, validated by the shared manifest contract."""
    from ro_tts_data.contracts import read_manifest_rows  # pylint: disable=import-outside-toplevel

    return [row.speaker for row in read_manifest_rows(Path(path))]
