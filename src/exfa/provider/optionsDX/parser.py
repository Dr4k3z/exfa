from __future__ import annotations

from collections.abc import Iterator
from csv import reader
from datetime import date as Date
from pathlib import Path

from exfa.data_model import Instrument, Maturity, Product, RefData
from exfa.data_model.utils import ExerciseType, OptionType

OPTION_TYPES: tuple[OptionType, ...] = ("C", "P")
REFERENCE_FIELDS = {
    "LAST": "close_price",
    "BID": "bid",
    "ASK": "ask",
    "IV": "implied_volatility",
    "DELTA": "delta",
    "GAMMA": "gamma",
    "VEGA": "vega",
    "THETA": "theta",
    "RHO": "rho",
    "VOLUME": "volume",
}
REQUIRED_COLUMNS = {"QUOTE_DATE", "EXPIRE_DATE", "STRIKE", "C_BID", "C_ASK", "P_BID", "P_ASK"}


def parse_option_quotes(
    path: Path, product: Product, exercise_type: ExerciseType
) -> Iterator[tuple[Instrument, RefData]]:
    """
    Read an OptionsDX EOD CSV or TXT file and validate each populated call and put.
    """

    maturities: dict[Date, Maturity] = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = reader(source, skipinitialspace=True, strict=True)
        columns = [column.strip().strip("[]").strip().upper() for column in next(rows, [])]
        if missing := REQUIRED_COLUMNS.difference(columns):
            raise ValueError(f"{path}: missing OptionsDX columns {sorted(missing)}")
        if len(set(columns)) != len(columns):
            raise ValueError(f"{path}: duplicate OptionsDX columns")

        for values in rows:
            if not values:
                continue
            try:
                row = dict(
                    zip(columns, (value.strip() or None for value in values), strict=True)
                )
                quote_date = Date.fromisoformat(row["QUOTE_DATE"] or "")
                expiry = Date.fromisoformat(row["EXPIRE_DATE"] or "")
                if expiry not in maturities:
                    maturities[expiry] = Maturity(product=product, maturity_date=expiry)

                for option_type in OPTION_TYPES:
                    fields = {
                        field: row.get(f"{option_type}_{suffix}")
                        for suffix, field in REFERENCE_FIELDS.items()
                    }
                    if all(value is None for value in fields.values()):
                        continue

                    # The shared database format stores implied volatility in percent.
                    volatility = fields.pop("implied_volatility")
                    instrument = Instrument.model_validate(
                        {
                            "maturity": maturities[expiry],
                            "strike": row["STRIKE"],
                            "option_type": option_type,
                            "exercise_type": exercise_type,
                            "currency": product.underlying_currency,
                        }
                    )
                    observation = RefData.model_validate(
                        {
                            "date": quote_date,
                            "instrument_id": instrument.instrument_id,
                            "implied_volatility": float(volatility) * 100
                            if volatility is not None
                            else None,
                            **fields,
                        }
                    )
                    yield instrument, observation
            except ValueError as error:
                raise ValueError(f"{path}:{rows.line_num}: {error}") from error
