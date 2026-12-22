import re
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from datetime import date as Date
from time import sleep
from uuid import UUID

from lseg.data.errors import LDError
from pydantic import TypeAdapter, ValidationError
lazy import polars as pl

from exfa import PolarsAdapter, PostgresProvider
from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import EquityFundamental, equity_fundamental_to_dataframe
from exfa.provider import LsegDataProvider
from exfa.provider.lseg import ReferencePayload
from exfa.utils import get_last_trading_day, logger

_DATE_ADAPTER = TypeAdapter(Date)


def normalize_reference_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def normalize_reference_record(record: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in record.items():
        normalized = normalize_reference_column(name)
        if normalized in result:
            raise ValueError(f"Duplicate reference column: {name}")
        result[normalized] = value
    return result


def get_reference_value(record: Mapping[str, object], *aliases: str) -> object:
    for alias in aliases:
        key = normalize_reference_column(alias)
        if key in record:
            return record[key]
    raise ValueError(f"None of the columns {aliases} found in reference record: {record}")


def request_fundamental_payloads(
    provider: LsegDataProvider[pl.DataFrame],
    assets: Sequence[str],
    field: str,
    parameters: dict[str, object],
) -> list[ReferencePayload]:
    fields = [f"{field}.date", field]
    try:
        return provider.request_reference_payloads(assets, fields, parameters)
    except LDError as error:
        if error.code != 400 or not (error.message or "").startswith(
            "Backend error. 400 Bad Request"
        ):
            raise
        logger.warning(f"LSEG backend rejected {field}. Retrying once.")
        sleep(1)

    return provider.request_reference_payloads(assets, fields, parameters)


def get_equity_fundamentals(
    provider: LsegDataProvider[pl.DataFrame],
    product_ids: Mapping[str, UUID],
    start_date: Date,
    end_date: Date,
    frequency: str = "D",
    currency: str | None = None,
) -> list[EquityFundamental]:
    parameters: dict[str, object] = {
        "SDate": start_date.isoformat(),
        "EDate": end_date.isoformat(),
        "Frq": frequency,
    }

    if currency is not None:
        parameters["Curn"] = currency

    observations: dict[tuple[UUID, Date], dict[str, object]] = {}

    for field in EquityFundamental.lseg_fields():
        payloads = request_fundamental_payloads(provider, list(product_ids), field, parameters)

        for payload in payloads:
            for record in payload.iter_records():
                values = normalize_reference_record(record)

                ric = get_reference_value(values, "Instrument", "RIC", "asset")
                if not isinstance(ric, str):
                    raise TypeError(f"Invalid underlying RIC: {ric!r}")

                product_id = product_ids.get(ric, None)
                if product_id is None:
                    logger.error(f"RIC {ric} doesn't match any UUID")
                    continue

                date_columns = [key for key in values if key.endswith("date")]
                value_columns = [
                    key
                    for key in values
                    if key not in {"instrument", "ric", "asset"} and key not in date_columns
                ]

                raw_date = values[date_columns[0]]
                value = values[value_columns[0]]

                if value is None:
                    continue

                try:
                    date = _DATE_ADAPTER.validate_python(raw_date)
                except ValidationError as error:
                    logger.warning(
                        f"Skipping {field} for {ric} with invalid date {raw_date!r}. {error}"
                    )
                    continue

                key = (product_id, date)

                observation = observations.setdefault(
                    key,
                    {
                        "product_id": product_id,
                        "date": date,
                    },
                )

                if field in observation and observation[field] != value:
                    raise ValueError(f"Conflicting {field} values for {ric} on {date}")

                observation[field] = value

    fundamentals: list[EquityFundamental] = []
    for (product_id, date), record in sorted(observations.items()):
        try:
            fundamentals.append(EquityFundamental.model_validate(record))
        except ValidationError as error:
            logger.warning(
                f"Skipping fundamentals for product {product_id} on {date}. {error}"
            )

    return fundamentals


def load_products(
    provider: PostgresProvider[pl.DataFrame], names: Sequence[str] | None = None
) -> Mapping[str, UUID]:
    product_ids = provider.find_products(names)
    products = provider.get_products(product_ids)

    return {
        ric: UUID(product_id)
        for product_id, ric in products.select("product_id", "underlying_ric").iter_rows()
    }


def parse_args() -> Namespace:
    parser = ArgumentParser()

    parser.add_argument("--products", type=str, default=None)
    parser.add_argument("--start-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=None)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    start_date = (
        args.start_date
        if args.start_date is not None
        else get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    )
    end_date = (
        args.end_date
        if args.end_date is not None
        else get_last_trading_day(TradingCalendar.NASDAQ, n_last=1)
    )

    with PostgresProvider(adapter=PolarsAdapter()) as postgres_provider:
        product_ids = load_products(postgres_provider, args.products)

        with LsegDataProvider(adapter=PolarsAdapter()) as lseg_provider:
            equity_trbc = get_equity_fundamentals(
                lseg_provider, product_ids, start_date, end_date
            )

        df = equity_fundamental_to_dataframe(equity_trbc)
        result = postgres_provider.insert_dataframe_into_table(
            tables_registry.EquityFundamentals_Table,
            df,
            conflict_columns=("date", "product_id"),
        )
    if result.rejected_rows:
        logger.warning(f"{len(result.rejected_rows)} rejected")
    logger.info(f"Inserted {result.inserted} rows")
