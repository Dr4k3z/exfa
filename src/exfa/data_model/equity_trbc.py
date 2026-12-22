from collections.abc import Iterable
from typing import final, override
from uuid import UUID

lazy import polars as pl

from .utils import DataModel, polars_dtype


@final
class EquityTRBC(DataModel):
    product_id: UUID
    country_of_headquarters: str | None = None
    trbc_economic_sector_name: str | None = None
    trbc_business_sector_name: str | None = None
    trbc_industry_group_name: str | None = None
    trbc_industry_name: str | None = None

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @classmethod
    def polars_schema(cls) -> pl.Schema:
        return pl.Schema(
            {
                name: polars_dtype(
                    UUID if name == "product_id" else cls.model_fields[name].annotation
                )
                for name in cls.database_fields()
            }
        )


def equity_trbc_to_dataframe(observations: Iterable[EquityTRBC]) -> pl.DataFrame:
    records = [
        {
            **observation.to_db_row(),
            "product_id": str(observation.product_id),
        }
        for observation in observations
    ]

    return pl.from_dicts(
        records,
        schema=EquityTRBC.polars_schema(),
    )
