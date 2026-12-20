from __future__ import annotations

from typing import Annotated, final, override
from uuid import UUID

from pydantic import Field, StringConstraints

from .utils import DataModel, compute_option_uuid

type ProductName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]

type UnderlyingRic = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^\S+$"),
]


type MetadataLabel = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


@final
class Product(DataModel):
    name: ProductName
    product_id: UUID = Field(
        default_factory=lambda data: compute_option_uuid("product", data["name"])
    )
    underlying_ric: UnderlyingRic | None = None
    market_venue: MetadataLabel | None = None
    asset_type: MetadataLabel | None = None
    underlying_currency: MetadataLabel | None = None

    @classmethod
    def from_underlying_ric(cls, ric: str) -> Product:
        """
        Use the RIC root as the product name and retain the full quote RIC.
        """

        underlying_ric = ric.strip()
        active_ric = underlying_ric.partition("^")[0]
        root, _, _ = active_ric.rpartition(".")
        return cls(name=root or active_ric, underlying_ric=underlying_ric)

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @override
    def __str__(self) -> str:
        return f"{self.name}"
