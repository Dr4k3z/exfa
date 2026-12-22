import re
from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from uuid import UUID

from pydantic import ValidationError
lazy import polars as pl

from exfa import PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model import EquityTRBC, equity_trbc_to_dataframe
from exfa.provider import LsegDataProvider
from exfa.utils import logger

EQUITY_TRBC_FIELDS = {
    "TR.HeadquartersCountry": "country_of_headquarters",
    "TR.TRBCEconomicSector": "trbc_economic_sector_name",
    "TR.TRBCBusinessSector": "trbc_business_sector_name",
    "TR.TRBCIndustryGroup": "trbc_industry_group_name",
    "TR.TRBCIndustry": "trbc_industry_name",
}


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


def get_trbc(
    provider: LsegDataProvider[pl.DataFrame], product_ids: Mapping[str, UUID]
) -> list[EquityTRBC]:
    payloads = provider.request_reference_payloads(list(product_ids), list(EQUITY_TRBC_FIELDS))
    observations: dict[UUID, EquityTRBC] = {}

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

            try:
                observation = EquityTRBC.model_validate(
                    {
                        "product_id": product_id,
                        **{
                            name: get_reference_value(values, field, name)
                            for field, name in EQUITY_TRBC_FIELDS.items()
                        },
                    }
                )
                observations[product_id] = observation
            except ValidationError as error:
                logger.error(f"Error for RIC {ric}: {error}")

    missing = set(product_ids.values()) - observations.keys()
    if missing:
        logger.warning(f"No TRBC classifications returned for {len(missing):,} products")

    return list(observations.values())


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

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    with PostgresProvider(adapter=PolarsAdapter()) as postgres_provider:
        product_ids = load_products(postgres_provider, args.products)

        with LsegDataProvider(adapter=PolarsAdapter()) as lseg_provider:
            equity_trbc = get_trbc(lseg_provider, product_ids)

        df = equity_trbc_to_dataframe(equity_trbc)
        result = postgres_provider.insert_dataframe_into_table(
            tables_registry.EquityTRBC_Table, df, conflict_columns=("product_id",)
        )

    if result.rejected_rows:
        logger.warning(f"{len(result.rejected_rows)} rejected")
    logger.info(f"Inserted {result.inserted} rows")
