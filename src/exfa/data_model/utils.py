from __future__ import annotations

from abc import ABC, abstractmethod
from decimal import Decimal
from typing import Annotated, Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

type OptionType = Literal["C", "P"]
type ExerciseType = Literal["E", "A"]

type Strike = Annotated[
    Decimal,
    Field(gt=0, allow_inf_nan=False),
]


def compute_option_uuid(kind: str, *parts: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"urn:exfa:lseg:options:{kind}:" + "/".join(parts))


def format_strike(strike: Decimal) -> str:
    canonical = format(strike, "f")
    return canonical.rstrip("0").rstrip(".") if "." in canonical else canonical


class DataModel(BaseModel, ABC):
    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    @classmethod
    @abstractmethod
    def database_fields(cls) -> tuple[str, ...]: ...

    def to_db_row(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.database_fields()}
