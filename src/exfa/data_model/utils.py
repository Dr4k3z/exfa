from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date as Date
from decimal import Decimal
from types import UnionType
from typing import Annotated, Literal, get_args, get_origin
from uuid import NAMESPACE_URL, UUID, uuid5

import polars as pl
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


PYTHON_TO_POLARS: dict[object, pl.DataType] = {
    str: pl.String(),
    int: pl.Int64(),
    float: pl.Float64(),
    bool: pl.Boolean(),
    Date: pl.Date(),
    UUID: pl.String(),
}


def polars_dtype(annotation: object) -> pl.DataType:
    origin = get_origin(annotation)
    if origin is Annotated:
        return polars_dtype(get_args(annotation)[0])

    if origin is UnionType:
        args = get_args(annotation)
        if len(args) == 2 and type(None) in args:
            return polars_dtype(next(arg for arg in args if arg is not type(None)))

    if annotation not in PYTHON_TO_POLARS:
        raise TypeError(f"Unsupported annotation: {annotation}")

    return PYTHON_TO_POLARS[annotation]
