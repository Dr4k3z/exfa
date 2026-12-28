from __future__ import annotations

from typing import Annotated, final, override
from uuid import UUID

from pydantic import (
    Field,
    StringConstraints,
    computed_field,
)

from .maturities import Maturity
from .products import MetadataLabel
from .utils import (
    DataModel,
    ExerciseType,
    OptionType,
    Strike,
    compute_option_uuid,
    format_strike,
)


@final
class Instrument(DataModel):
    maturity: Maturity
    strike: Strike
    option_type: OptionType
    exercise_type: ExerciseType | None
    currency: MetadataLabel | None = None
    lseg_ric: (
        Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^\S+$")] | None
    ) = None

    instrument_id: UUID = Field(
        default_factory=lambda data: compute_option_uuid(
            "instrument",
            str(data["maturity"].maturity_id),
            format_strike(data["strike"]),
            data["option_type"],
        )
    )

    @property
    def product_id(self) -> UUID:
        return self.maturity.product_id

    @property
    def maturity_id(self) -> UUID:
        return self.maturity.maturity_id

    @computed_field
    @property
    def instrument_name(self) -> str:
        return (
            f"{self.maturity.product.name} "
            f"{self.maturity.maturity_date.isoformat()} "
            f"{format_strike(self.strike)} "
            f"{self.option_type}"
        )

    @classmethod
    @override
    def database_fields(cls) -> tuple[str, ...]:
        return (
            "instrument_id",
            "maturity_id",
            "strike",
            "option_type",
            "instrument_name",
            "exercise_type",
            "currency",
            "lseg_ric",
        )
