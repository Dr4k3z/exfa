from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date as Date
from decimal import Decimal, InvalidOperation
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

import polars as pl
from lseg.data.errors import EndpointError

from exfa import LsegDataProvider, PolarsAdapter
from exfa.provider import LsegSchemaError
from exfa.provider.lseg_provider import parse_date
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
OPTION_PRICE_FIELDS = {"TR.CLOSEPRICE": "close", "TR.BIDPRICE": "bid", "TR.ASKPRICE": "ask"}
OPTION_SUPPLEMENTAL_FIELDS = {
    "TR.SETTLEMENTPRICE": "settlement",
    "TR.IMPLIEDVOLATILITY": "implied_volatility",
    "TR.EXCHANGEPROVIDEDIMPLIEDVOLATILITY": "exchange_implied_volatility",
}
PRODUCT_SCHEMA = {
    "product_uuid": pl.String,
    "underlying_ric": pl.String,
    "market": pl.String,
    "asset_type": pl.String,
    "underlying_currency": pl.String,
}
MATURITY_SCHEMA = {"maturity_uuid": pl.String, "product_uuid": pl.String, "expiry": pl.Date}
STRIKE_SCHEMA = {
    "strike_uuid": pl.String,
    "maturity_uuid": pl.String,
    "strike": pl.Decimal(38, 12),
}
CONTRACT_SCHEMA = {
    "contract_uuid": pl.String,
    "strike_uuid": pl.String,
    "ric": pl.String,
    "side": pl.String,
    "currency": pl.String,
    "contract_type": pl.String,
}
OPTION_PRICE_SCHEMA = {
    "date": pl.Date,
    "contract_uuid": pl.String,
    **{
        name: pl.Float64
        for name in (*OPTION_PRICE_FIELDS.values(), *OPTION_SUPPLEMENTAL_FIELDS.values())
    },
}


def compute_option_uuid(kind: str, *parts: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"urn:exfa:lseg:options:{kind}:" + "/".join(parts)))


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
    canonical = format(strike, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    if len(canonical.partition(".")[2]) > 12:
        raise LsegSchemaError(f"Option strike exceeds Parquet decimal precision: {value!r}")
    return Decimal(canonical)


def build_option_catalog(
    products: Sequence[OptionProduct],
    hits: dict[str, list[dict[str, object]]],
) -> dict[str, pl.DataFrame]:
    """
    Build the product, maturity, strike, and contract tables with stable UUIDs.
    """

    product_rows = []
    maturity_rows: dict[str, dict[str, object]] = {}
    strike_rows: dict[str, dict[str, object]] = {}
    contracts_by_ric: dict[str, dict[str, object]] = {}
    for product in products:
        underlying = product.underlying_ric
        product_uuid = compute_option_uuid("product", underlying)
        product_rows.append(
            {
                "product_uuid": product_uuid,
                "underlying_ric": underlying,
                "market": product.market,
                "asset_type": product.asset_type,
                "underlying_currency": product.underlying_currency,
            }
        )
        excluded = 0
        for hit in hits[underlying]:
            side = str(hit.get("CallPutOption")).strip().lower()
            side = {"c": "call", "p": "put"}.get(side, side)
            if side not in {"call", "put"}:
                excluded += 1
                continue
            ric = hit.get("RIC")
            expiry_time = parse_date(hit.get("ExpiryDate"))
            if not isinstance(ric, str) or not ric or expiry_time is None:
                raise LsegSchemaError(f"Invalid option contract for {underlying}: {hit!r}")
            expiry = expiry_time.date()
            strike = parse_strike(hit.get("StrikePrice"))
            maturity_uuid = compute_option_uuid("maturity", product_uuid, expiry.isoformat())
            strike_uuid = compute_option_uuid("strike", maturity_uuid, format(strike, "f"))
            maturity_rows[maturity_uuid] = {
                "maturity_uuid": maturity_uuid,
                "product_uuid": product_uuid,
                "expiry": expiry,
            }
            strike_rows[strike_uuid] = {
                "strike_uuid": strike_uuid,
                "maturity_uuid": maturity_uuid,
                "strike": strike,
            }
            contract = {
                "contract_uuid": compute_option_uuid("contract", strike_uuid, side, ric),
                "strike_uuid": strike_uuid,
                "ric": ric,
                "side": side,
                "currency": hit.get("Currency"),
                "contract_type": hit.get("ContractType"),
            }
            if contracts_by_ric.setdefault(ric, contract) != contract:
                raise LsegSchemaError(
                    f"LSEG returned conflicting option definitions for {ric}"
                )
        if excluded:
            logger.info(
                f"Excluded {excluded:,} contracts without a call/put side for {underlying}"
            )
        if excluded == len(hits[underlying]):
            logger.warning(f"LSEG Search returned no call or put contracts for {underlying}")

    return {
        "products": pl.DataFrame(product_rows, schema=PRODUCT_SCHEMA),
        "maturities": pl.DataFrame(list(maturity_rows.values()), schema=MATURITY_SCHEMA),
        "strikes": pl.DataFrame(list(strike_rows.values()), schema=STRIKE_SCHEMA),
        "contracts": pl.DataFrame(list(contracts_by_ric.values()), schema=CONTRACT_SCHEMA),
    }


def pull_option_prices(
    provider: LsegDataProvider[pl.DataFrame],
    contracts: pl.DataFrame,
    start_date: Date,
    end_date: Date,
    batch_size: int,
) -> pl.DataFrame:
    """
    Pull daily option prices and available supplemental fields for discovered RICs.
    """

    batches: list[pl.DataFrame] = []
    adapter = PolarsAdapter()
    for batch in batched(contracts["ric"].to_list(), batch_size, strict=False):
        data = provider.request_timeseries_fields(
            batch, OPTION_PRICE_FIELDS, start_date, end_date
        )
        prices = adapter.shape_raw_data(data, index=("date", "asset"))
        for field, column in OPTION_SUPPLEMENTAL_FIELDS.items():
            try:
                data = provider.request_timeseries_fields(
                    batch, {field: column}, start_date, end_date
                )
            except (EndpointError, LsegSchemaError) as error:
                logger.warning(
                    f"LSEG {field} request failed for {len(batch)} RICs starting at "
                    f"{batch[0]}: {error}"
                )
                prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias(column))
            else:
                supplemental = adapter.shape_raw_data(data, index=("date", "asset"))
                prices = prices.join(
                    supplemental,
                    on=["date", "asset"],
                    how="full",
                    coalesce=True,
                    validate="1:1",
                )
        batches.append(
            prices.cast(
                {
                    column: pl.Float64
                    for column in OPTION_PRICE_SCHEMA
                    if column not in {"date", "contract_uuid"}
                }
            )
        )

    if not batches:
        return pl.DataFrame(schema=OPTION_PRICE_SCHEMA)
    prices = pl.concat(batches).with_columns(pl.col("date").cast(pl.Date))
    joined = prices.join(
        contracts.select("ric", "contract_uuid", "expiry"),
        left_on="asset",
        right_on="ric",
        how="left",
        validate="m:1",
    )
    if joined["contract_uuid"].null_count():
        raise LsegSchemaError("LSEG returned prices for RICs outside the option catalog")
    observations = joined.filter(
        pl.col("date").is_between(start_date, end_date) & (pl.col("date") <= pl.col("expiry"))
    ).select(*OPTION_PRICE_SCHEMA)
    if observations.select("date", "contract_uuid").is_duplicated().any():
        raise LsegSchemaError(
            "LSEG returned multiple daily observations for an option contract"
        )
    return observations.sort("date", "contract_uuid")


def pull_option_data(
    provider: LsegDataProvider[pl.DataFrame],
    products: Sequence[OptionProduct],
    start_date: Date,
    end_date: Date,
    last_expiry: Date | None,
    batch_size: int,
) -> dict[str, pl.DataFrame]:
    """
    Collect a catalog and its daily underlying and option observations.
    """

    underlyings = [product.underlying_ric for product in products]
    hits = provider.request_option_contracts(underlyings, start_date, last_expiry)
    tables = build_option_catalog(products, hits)
    logger.info(
        f"Downloading daily prices for {len(products):,} underlyings and "
        f"{tables['contracts'].height:,} option contracts"
    )
    data = provider.request_timeseries_fields(
        underlyings, {"TR.PRICECLOSE": "close"}, start_date, end_date
    )
    underlying_prices = (
        PolarsAdapter()
        .shape_raw_data(data, index=("date", "asset"))
        .with_columns(pl.col("date").cast(pl.Date), pl.col("close").cast(pl.Float64))
        .filter(pl.col("date").is_between(start_date, end_date))
    )
    tables["underlying_prices"] = underlying_prices.join(
        tables["products"].select("underlying_ric", "product_uuid"),
        left_on="asset",
        right_on="underlying_ric",
        how="left",
        validate="m:1",
    ).select("date", "product_uuid", "close")
    underlying = tables["underlying_prices"]
    if (
        underlying["product_uuid"].null_count()
        or underlying.select("date", "product_uuid").is_duplicated().any()
    ):
        raise LsegSchemaError("Unexpected RICs or duplicate dates in underlying prices")
    contracts = (
        tables["contracts"]
        .join(
            tables["strikes"].select("strike_uuid", "maturity_uuid"),
            on="strike_uuid",
            validate="m:1",
        )
        .join(
            tables["maturities"].select("maturity_uuid", "expiry"),
            on="maturity_uuid",
            validate="m:1",
        )
    )
    tables["option_prices"] = pull_option_prices(
        provider, contracts, start_date, end_date, batch_size
    )
    return tables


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


def main() -> None:
    parser = ArgumentParser(
        description="Download daily LSEG option data to local Parquet files."
    )
    parser.add_argument("--output", required=True, type=Path, help="New dataset directory")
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
    if args.output.exists():
        parser.error("--output must be a new directory.")

    products = [PILOT_PRODUCTS[key] for key in dict.fromkeys(args.product or PILOT_PRODUCTS)]
    with LsegDataProvider(adapter=PolarsAdapter()) as provider:
        tables = pull_option_data(
            provider, products, start, end, args.expiry_through, args.batch_size
        )
    save_option_data(tables, args.output)
    for name, table in tables.items():
        logger.info(f"Saved {table.height:,} rows to {args.output / (name + '.parquet')}")


if __name__ == "__main__":
    main()
