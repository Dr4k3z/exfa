from collections.abc import Iterable
from typing import Self, final, override
from uuid import UUID

from pydantic import ConfigDict, Field, model_validator
lazy import polars as pl

from .utils import DataModel, polars_dtype


@final
class EquityTRBC(DataModel):
    model_config = ConfigDict(
        validate_by_name=True,
        validate_by_alias=True,
    )

    product_id: UUID

    country_of_headquarters: str | None = Field(
        default=None, validation_alias="TR.HeadquartersCountry"
    )
    trbc_economic_sector_name: str | None = Field(
        default=None, validation_alias="TR.TRBCEconomicSector"
    )
    trbc_business_sector_name: str | None = Field(
        default=None, validation_alias="TR.TRBCBusinessSector"
    )
    trbc_industry_group_name: str | None = Field(
        default=None, validation_alias="TR.TRBCIndustryGroup"
    )
    trbc_industry_name: str | None = Field(default=None, validation_alias="TR.TRBCIndustry")

    @model_validator(mode="after")
    def validate_classification(self) -> Self:
        if all(
            value is None
            for value in (
                self.trbc_economic_sector_name,
                self.trbc_business_sector_name,
                self.trbc_industry_group_name,
                self.trbc_industry_name,
            )
        ):
            raise ValueError("Missing TRBC classification")

        return self

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return tuple(cls.model_fields)

    @classmethod
    def lseg_fields(cls) -> tuple[str, ...]:
        return tuple(
            field.validation_alias
            for field in cls.model_fields.values()
            if isinstance(field.validation_alias, str)
        )

    @classmethod
    def polars_schema(cls) -> pl.Schema:
        return pl.Schema(
            {
                name: polars_dtype(cls.model_fields[name].annotation)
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
