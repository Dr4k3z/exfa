from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Self, cast, override

from pydantic import (
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from exfa.utils import logger

from .errors import LsegSchemaError

type LsegValue = str | int | float | None


class Payload(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    @model_validator(mode="before")
    @classmethod
    def validate_payload(cls, raw: object) -> object:
        if not isinstance(raw, dict):
            raise TypeError("Payload must be a dictionary")
        if (error := raw.get("error")) is not None:
            raise ValueError(f"LSEG payload error: {error}")
        return raw

    @abstractmethod
    def iter_records(self) -> Iterator[dict[str, object]]: ...


class HistoricalPayload(Payload):
    ric: str = Field(validation_alias=AliasPath("universe", "ric"))

    headers: list[str] = Field(default_factory=list)
    data: list[list[object]] = Field(default_factory=list)
    status: dict[str, object] | None = None

    @field_validator("headers", mode="before")
    @classmethod
    def parse_headers(cls, value: object) -> object:
        if isinstance(value, list):
            return [
                header["name"] if isinstance(header, dict) and "name" in header else header
                for header in value
            ]

        return value

    @model_validator(mode="after")
    def validate_table(self) -> Self:
        has_headers = "headers" in self.model_fields_set
        has_data = "data" in self.model_fields_set
        if has_headers != has_data:
            raise ValueError("Incomplete historical payload")
        if not has_headers and self.status is None:
            raise ValueError("Missing historical data and status")
        if len(set(self.headers)) != len(self.headers):
            raise ValueError("Duplicate historical headers")
        if any(len(row) != len(self.headers) for row in self.data):
            raise ValueError("Invalid historical row width")

        return self

    @override
    def iter_records(self) -> Iterator[dict[str, object]]:
        for row in self.data:
            yield dict(zip(self.headers, row, strict=True))


class ReferencePayload(Payload):
    headers: list[dict[str, object]]
    data: list[list[object]]

    @field_validator("headers", mode="before")
    @classmethod
    def unwrap_headers(cls, value: object) -> object:
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
            return value[0]
        return value

    @model_validator(mode="after")
    def validate_table(self) -> Self:
        columns = self.columns
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate reference headers")
        if any(len(row) != len(columns) for row in self.data):
            raise ValueError("Invalid reference row width")
        return self

    @override
    def iter_records(self) -> Iterator[dict[str, object]]:
        columns = self.columns
        for row in self.data:
            yield dict(zip(columns, row, strict=True))

    @property
    def columns(self) -> list[str]:
        names: list[str] = []
        for header in self.headers:
            name = header.get("title") or header.get("displayName") or header.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid reference column name")
            names.append(name)
        return names


class SearchPayload(Payload):
    total: int = Field(validation_alias="Total", ge=0)
    hits: list[dict[str, object]] = Field(validation_alias="Hits", default_factory=list)
    navigators: dict[str, object] | None = Field(validation_alias="Navigators", default=None)

    @model_validator(mode="after")
    def validate_count(self) -> Self:
        if len(self.hits) > self.total:
            raise ValueError("Hit count exceeds total results")

        return self

    @override
    def iter_records(self) -> Iterator[dict[str, object]]:
        yield from self.hits


def iter_raw_payloads(raw: object) -> Iterator[dict[str, object]]:
    if isinstance(raw, list):
        for item in raw:
            yield from iter_raw_payloads(item)
    elif isinstance(raw, dict):
        if not all(isinstance(key, str) for key in raw):
            raise LsegSchemaError("LSEG payload keys must be strings")
        yield cast(dict[str, object], raw)
    else:
        LsegSchemaError(f"Unexpected LSEG payload type: {type(raw).__name__}")


def iter_payloads[P: Payload](raw: object, payload_type: type[P]) -> Iterator[P]:
    for record in iter_raw_payloads(raw):
        payload = payload_type.model_validate(record)

        if isinstance(payload, HistoricalPayload):
            if payload.status is not None:
                logger.warning(f"LSEG status for {payload.ric}: {payload.status}")
            if not payload.data:
                continue

        yield payload
