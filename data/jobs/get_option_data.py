from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

import polars as pl

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.data_model.instruments import Instrument
from exfa.data_model.maturities import Maturity
from exfa.data_model.products import Product
from exfa.data_model.utils import format_strike
from exfa.provider import LsegSchemaError
from exfa.provider.lseg_provider import parse_date
from exfa.provider.option_quotes import (
    OPTION_CLOSE_FIELDS,
    OPTION_PRICE_SCHEMA,
    enrich_option_exercise_styles,
    parse_listed_instrument,
    pull_option_prices,
    reconcile_catalog_ids,
    write_option_reference_prices,
    write_option_table,
)
from exfa.utils import get_last_business_date, logger


@dataclass(frozen=True, slots=True)
class OptionProduct:
    underlying_ric: str
    market: str
    asset_type: str
    underlying_currency: str


PILOT_PRODUCTS = {
    "apple": OptionProduct("AAPL.O", "US", "equity", "USD"),
    "sp500": OptionProduct(".SPX", "US", "index", "USD"),
    "sap": OptionProduct("SAPG.DE", "EU", "equity", "EUR"),
    "euro_stoxx50": OptionProduct(".STOXX50E", "EU", "index", "EUR"),
}
PRODUCT_SCHEMA = {
    "product_id": pl.String,
    "name": pl.String,
    "underlying_ric": pl.String,
    "market": pl.String,
    "asset_type": pl.String,
    "underlying_currency": pl.String,
}
MATURITY_SCHEMA = {"maturity_id": pl.String, "product_id": pl.String, "maturity_date": pl.Date}
INSTRUMENT_SCHEMA = {
    "instrument_id": pl.String,
    "maturity_id": pl.String,
    "name": pl.String,
    "strike": pl.Decimal(38, 12),
    "option_type": pl.String,
    "exercise_type": pl.String,
    "currency": pl.String,
    "instrument_name": pl.String,
}
CONTRACT_SCHEMA = {
    "instrument_id": pl.String,
    "ric": pl.String,
    "currency": pl.String,
    "contract_type": pl.String,
}


def parse_strike(value: object) -> Decimal:
    """
    Canonicalize a strike and reject values the Parquet decimal would round.
    """

    try:
        strike = Decimal(str(value))
    except InvalidOperation as error:
        raise LsegSchemaError(f"Invalid option strike: {value!r}") from error
    if not strike.is_finite() or strike < 0:
        raise LsegSchemaError(f"Invalid option strike: {value!r}")
    if not strike:
        return Decimal(0)
    if strike.adjusted() >= 26 or strike.adjusted() < -12:
        raise LsegSchemaError(f"Option strike exceeds Parquet decimal precision: {value!r}")
    canonical = format_strike(strike)
    if len(canonical.partition(".")[2]) > 12:
        raise LsegSchemaError(f"Option strike exceeds Parquet decimal precision: {value!r}")
    return Decimal(canonical)


def build_option_catalog(
    products: Sequence[OptionProduct],
    hits: dict[str, list[dict[str, object]]],
) -> dict[str, pl.DataFrame]:
    """
    Build the domain catalog and retain each separately quoted LSEG contract.
    """

    product_rows = []
    maturities: dict[tuple[UUID, Date], Maturity] = {}
    instruments: dict[UUID, tuple[str, Instrument]] = {}
    contracts_by_ric: dict[str, dict[str, object]] = {}
    for selection in products:
        underlying = selection.underlying_ric
        product = Product.from_underlying_ric(underlying)
        product_rows.append(
            {
                "product_id": str(product.product_id),
                "name": product.name,
                "underlying_ric": underlying,
                "market": selection.market,
                "asset_type": selection.asset_type,
                "underlying_currency": selection.underlying_currency,
            }
        )
        excluded_sides = 0
        excluded_strikes = 0
        excluded_styles = 0
        for hit in hits[underlying]:
            side = str(hit.get("CallPutOption")).strip().lower()
            side = {"c": "call", "p": "put"}.get(side, side)
            if side not in {"call", "put"}:
                excluded_sides += 1
                continue
            ric = hit.get("RIC")
            expiry_time = parse_date(hit.get("ExpiryDate"))
            if not isinstance(ric, str) or not ric or expiry_time is None:
                raise LsegSchemaError(f"Invalid option contract for {underlying}: {hit!r}")
            expiry = expiry_time.date()
            strike = parse_strike(hit.get("StrikePrice"))
            if not strike:
                excluded_strikes += 1
                continue
            key = product.product_id, expiry
            if key not in maturities:
                maturities[key] = Maturity(product=product, maturity_date=expiry)
            instrument = parse_listed_instrument(maturities[key], hit)
            if instrument is None:
                excluded_styles += 1
                continue
            existing = instruments.get(instrument.instrument_id)
            if existing is None or ric < existing[0]:
                instruments[instrument.instrument_id] = (ric, instrument)
            contract = {
                "instrument_id": str(instrument.instrument_id),
                "ric": ric,
                "currency": hit.get("Currency"),
                "contract_type": hit.get("ContractType"),
            }
            if contracts_by_ric.setdefault(ric, contract) != contract:
                raise LsegSchemaError(
                    f"LSEG returned conflicting option definitions for {ric}"
                )
        if excluded_sides:
            logger.info(
                f"Excluded {excluded_sides:,} contracts without a call/put side for {underlying}"
            )
        if excluded_strikes:
            logger.info(
                f"Excluded {excluded_strikes:,} zero-strike contracts for {underlying}"
            )
        if excluded_styles:
            logger.warning(
                f"Skipped {excluded_styles:,} contracts without a supported exercise type for {underlying}"
            )
        if excluded_sides + excluded_strikes + excluded_styles == len(hits[underlying]):
            logger.warning(
                f"LSEG Search returned no eligible option contracts for {underlying}"
            )

    return {
        "products": pl.DataFrame(product_rows, schema=PRODUCT_SCHEMA),
        "maturities": pl.DataFrame(
            [
                (str(maturity.maturity_id), str(maturity.product_id), maturity.maturity_date)
                for maturity in maturities.values()
            ],
            schema=MATURITY_SCHEMA,
            orient="row",
        ),
        "instruments": pl.DataFrame(
            [
                (
                    str(instrument.instrument_id),
                    str(instrument.maturity_id),
                    instrument.instrument_name,
                    instrument.strike,
                    instrument.option_type,
                    instrument.exercise_type,
                    instrument.currency,
                    instrument.instrument_name,
                )
                for _, instrument in instruments.values()
            ],
            schema=INSTRUMENT_SCHEMA,
            orient="row",
        ),
        "contracts": pl.DataFrame(list(contracts_by_ric.values()), schema=CONTRACT_SCHEMA),
    }


def pull_option_data(
    provider: LsegDataProvider[pl.DataFrame],
    products: Sequence[OptionProduct],
    start_date: Date,
    end_date: Date,
    last_expiry: Date | None,
    batch_size: int,
    *,
    postgres_output: bool = False,
) -> dict[str, pl.DataFrame]:
    """
    Collect a catalog and its daily underlying and option observations.
    """

    underlyings = [product.underlying_ric for product in products]
    hits = provider.request_option_contracts(underlyings, start_date, last_expiry)
    hits = {ric: enrich_option_exercise_styles(provider, rows) for ric, rows in hits.items()}
    tables = build_option_catalog(products, hits)
    logger.info(
        f"Downloading daily prices for {len(products):,} underlyings and "
        f"{tables['contracts'].height:,} option contracts"
    )
    if not postgres_output:
        tables["underlying_prices"] = pull_underlying_prices(
            provider, underlyings, tables["products"], start_date, end_date
        )
    contracts = (
        tables["contracts"]
        .join(
            tables["instruments"].select("instrument_id", "maturity_id"),
            on="instrument_id",
            validate="m:1",
        )
        .join(
            tables["maturities"].select("maturity_id", "maturity_date"),
            on="maturity_id",
            validate="m:1",
        )
    )
    if postgres_output:
        tables["option_prices"] = pull_option_prices(
            provider,
            contracts,
            start_date,
            end_date,
            batch_size,
            price_fields=OPTION_CLOSE_FIELDS,
            supplemental_fields={},
        )
    else:
        tables["option_prices"] = pull_option_prices(
            provider, contracts, start_date, end_date, batch_size
        ).select(*OPTION_PRICE_SCHEMA)
    return tables


def pull_underlying_prices(
    provider: LsegDataProvider[pl.DataFrame],
    underlyings: Sequence[str],
    products: pl.DataFrame,
    start_date: Date,
    end_date: Date,
) -> pl.DataFrame:
    data = provider.request_timeseries_fields(
        underlyings, {"TR.PRICECLOSE": "close"}, start_date, end_date
    )
    underlying_prices = (
        PolarsAdapter()
        .shape_raw_data(data, index=("date", "asset"))
        .with_columns(pl.col("date").cast(pl.Date), pl.col("close").cast(pl.Float64))
        .filter(pl.col("date").is_between(start_date, end_date))
    )
    underlying = underlying_prices.join(
        products.select("underlying_ric", "product_id"),
        left_on="asset",
        right_on="underlying_ric",
        how="left",
        validate="m:1",
    ).select("date", "product_id", "close")
    if (
        underlying["product_id"].null_count()
        or underlying.select("date", "product_id").is_duplicated().any()
    ):
        raise LsegSchemaError("Unexpected RICs or duplicate dates in underlying prices")
    return underlying


def save_option_data(tables: dict[str, pl.DataFrame], output: Path) -> None:
    """
    Publish all Parquet tables together in a new directory.
    """

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        staging.mkdir()
        for name, table in tables.items():
            table.write_parquet(staging / f"{name}.parquet")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)


def save_option_data_to_postgres(
    postgres: PostgresProvider[pl.DataFrame], tables: dict[str, pl.DataFrame]
) -> None:
    """
    Publish the catalog and observations in one transaction.
    """

    with postgres.connection.transaction():
        products = tables["products"]
        write_option_table(
            postgres,
            tables_registry.Products_Table,
            products.drop("market"),
            ("underlying_ric",),
            immutable_columns=("product_id", "asset_type", "underlying_currency"),
        )
        stored_products = postgres.get_products(
            postgres.find_products(products["name"].to_list())
        )
        product_ids = reconcile_catalog_ids(products, stored_products, "product_id", ("name",))

        maturities = tables["maturities"].with_columns(
            pl.col("product_id").replace(product_ids)
        )
        maturity_keys = ("product_id", "maturity_date")
        write_option_table(
            postgres,
            tables_registry.Maturities_Table,
            maturities,
            maturity_keys,
            immutable_columns=("maturity_id",),
        )
        stored_maturities = postgres.get_maturities(
            postgres.find_maturities([UUID(value) for value in product_ids.values()])
        )
        maturity_ids = reconcile_catalog_ids(
            maturities, stored_maturities, "maturity_id", maturity_keys
        )

        instruments = tables["instruments"].with_columns(
            pl.col("maturity_id").replace(maturity_ids)
        )
        write_option_table(
            postgres,
            tables_registry.Instruments_Table,
            instruments.drop("instrument_name"),
            ("maturity_id", "strike", "option_type"),
            immutable_columns=("instrument_id", "exercise_type", "currency"),
        )
        stored_instruments = postgres.get_instruments(
            maturity_ids=[UUID(value) for value in maturity_ids.values()]
        )
        instrument_ids = reconcile_catalog_ids(
            instruments,
            stored_instruments,
            "instrument_id",
            ("maturity_id", "instrument_name"),
        )

        selected_rics = (
            tables["contracts"]
            .group_by("instrument_id")
            .agg(pl.col("ric").min())
            .with_columns(pl.col("instrument_id").replace_strict(instrument_ids))
        )
        prices = (
            tables["option_prices"]
            .with_columns(pl.col("instrument_id").replace_strict(instrument_ids))
            .join(selected_rics, on=("instrument_id", "ric"), how="semi")
        )
        write_option_reference_prices(postgres, prices)

    logger.info("Saved the option catalog and daily observations to PostgreSQL")


def main() -> None:
    parser = ArgumentParser(
        description="Download daily LSEG option data to PostgreSQL or local Parquet files."
    )
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument(
        "--output", type=Path, help="Write Parquet files in a new directory"
    )
    destination.add_argument(
        "--postgres", action="store_true", help="Write to configured PostgreSQL"
    )
    parser.add_argument(
        "--product", action="append", choices=PILOT_PRODUCTS, help="Repeat to select products"
    )
    parser.add_argument("--start-date", type=Date.fromisoformat)
    parser.add_argument("--end-date", type=Date.fromisoformat)
    parser.add_argument(
        "--expiry-through", type=Date.fromisoformat, help="Latest expiry to discover"
    )
    parser.add_argument(
        "--batch-size", type=int, default=25, help="RICs per option price request"
    )
    args = parser.parse_args()
    start = args.start_date or args.end_date or get_last_business_date()
    end = args.end_date or start
    if end < start or (args.expiry_through is not None and args.expiry_through < start):
        parser.error("End date and expiry cutoff must be on or after start date.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.output is not None and args.output.exists():
        parser.error("--output must be a new directory.")

    products = [PILOT_PRODUCTS[key] for key in dict.fromkeys(args.product or PILOT_PRODUCTS)]
    with LsegDataProvider(adapter=PolarsAdapter()) as provider:
        tables = pull_option_data(
            provider,
            products,
            start,
            end,
            args.expiry_through,
            args.batch_size,
            postgres_output=args.postgres,
        )
    if args.postgres:
        with PostgresProvider(adapter=PolarsAdapter()) as postgres:
            save_option_data_to_postgres(postgres, tables)
    else:
        save_option_data(tables, args.output)
        for name, table in tables.items():
            logger.info(f"Saved {table.height:,} rows to {args.output / (name + '.parquet')}")


if __name__ == "__main__":
    main()
