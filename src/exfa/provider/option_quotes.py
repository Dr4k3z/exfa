from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date as Date
from datetime import timedelta as TimeDelta
from decimal import Decimal, InvalidOperation
from itertools import batched
from math import isfinite

import polars as pl
from lseg.data.content import historical_pricing
from lseg.data.content.ipa import financial_contracts
from lseg.data.errors import LDError

from exfa.config import PostgresTable, tables_registry
from exfa.data_model.instruments import Instrument
from exfa.data_model.maturities import Maturity
from exfa.data_model.utils import ExerciseType, OptionType
from exfa.utils import logger

from .adapters import PolarsAdapter
from .lseg.lseg_provider import (
    LsegDataProvider,
    LsegSchemaError,
    PriceField,
    extract_lseg_error_codes,
    join_timeseries,
    normalize_prices,
    parse_date,
    parse_raw_table,
    rename_columns,
)
from .postgres_provider import PostgresProvider

OPTION_PRICE_FIELDS = {"TR.CLOSEPRICE": "close", "TR.BIDPRICE": "bid", "TR.ASKPRICE": "ask"}
OPTION_CLOSE_FIELDS = {"TR.CLOSEPRICE": "close"}
OPTION_SUPPLEMENTAL_FIELDS = {
    "TR.SETTLEMENTPRICE": "settlement",
    "TR.IMPLIEDVOLATILITY": "implied_volatility",
    "TR.EXCHANGEPROVIDEDIMPLIEDVOLATILITY": "exchange_implied_volatility",
}
OPTION_PRICE_SCHEMA = {
    "date": pl.Date,
    "instrument_id": pl.String,
    "ric": pl.String,
    **{
        name: pl.Float64
        for name in (*OPTION_PRICE_FIELDS.values(), *OPTION_SUPPLEMENTAL_FIELDS.values())
    },
}
UNAVAILABLE_OPTION_PRICE_CODES = {
    "TS.Interday.UserNotPermission.70112",
    "TS.Interday.UserRequestError.90001",
    "TS.Intraday.UserRequestError.90001",
}


def format_option_history_ric(ric: str, expiry: Date, as_of: Date) -> str:
    """
    Append LSEG's archive suffix to an expired option's active RIC.
    """

    if as_of <= expiry or "^" in ric:
        return ric
    month = "ABCDEFGHIJKL"[expiry.month - 1]
    return f"{ric}^{month}{expiry.year % 100:02d}"


def fetch_option_closes(
    provider: LsegDataProvider[pl.DataFrame], ric: str, start_date: Date, end_date: Date
) -> dict[Date, float] | None:
    """
    Fetch positive daily closes for one exact option RIC from Historical Pricing.
    Return None for a RIC that Historical Pricing does not cover or entitle.
    """

    field = PriceField.CLOSE
    try:
        response = historical_pricing.summaries.Definition(
            universe=ric,
            start=start_date,
            end=min(end_date, Date.max - TimeDelta(days=1)) + TimeDelta(days=1),
            fields=[field],
        ).get_data(session=provider.session)
    except LDError as error:
        responses = getattr(error, "response", None)
        parts = responses if isinstance(responses, list) else [responses]
        codes = {entry.code for part in parts for entry in getattr(part, "errors", ()) or ()}
        if codes and codes <= UNAVAILABLE_OPTION_PRICE_CODES:
            return None
        if getattr(error, "code", None) is None and len(codes) == 1:
            code = next(iter(codes))
            if isinstance(code, int):
                raise LDError(code=code, message=str(error)) from error
        raise

    if not response.is_success or response.errors:
        codes = {error.code for error in response.errors or ()}
        if codes and codes <= UNAVAILABLE_OPTION_PRICE_CODES:
            return None
        code = next(iter(codes)) if len(codes) == 1 else None
        error_args = {"code": code} if isinstance(code, int) else {}
        raise LDError(
            message=f"LSEG Historical Pricing failed for {ric}: {response.errors}",
            **error_args,
        )

    raw = getattr(response.data, "raw", None)
    if not isinstance(raw, dict):
        raise LsegSchemaError(f"Invalid Historical Pricing response for {ric}")
    universe = raw.get("universe")
    if not isinstance(universe, Mapping) or universe.get("ric") != ric:
        raise LsegSchemaError(f"Historical Pricing response did not identify {ric}")
    data = normalize_prices(raw, [ric], field)
    closes: dict[Date, float] = {}
    for timestamp, close in zip(data["date"], data["close"], strict=True):
        date = parse_date(timestamp)
        if date is None or not start_date <= date.date() <= end_date:
            continue
        if isinstance(close, (int, float)) and isfinite(close) and close > 0:
            if date.date() in closes:
                raise LsegSchemaError(f"Multiple daily closes for {ric} on {date.date()}")
            closes[date.date()] = float(close)
    return closes


def parse_exercise_type(value: object) -> ExerciseType | None:
    if not isinstance(value, str):
        return None
    label = value.strip().casefold().split()
    if label and label[0] in {"a", "amer", "american"}:
        return "A"
    if label and label[0] in {"e", "euro", "european"}:
        return "E"
    return None


def parse_option_type(value: object) -> OptionType | None:
    side = str(value).strip().lower()
    if side in {"c", "call"}:
        return "C"
    if side in {"p", "put"}:
        return "P"
    return None


def enrich_option_exercise_styles(
    provider: LsegDataProvider[pl.DataFrame], hits: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    """
    Resolve exercise styles from LSEG's listed-option contract service when Search omits them.
    """

    pending = dict.fromkeys(
        ric
        for hit in hits
        if isinstance(ric := hit.get("RIC"), str)
        and ric.strip()
        and parse_option_type(hit.get("CallPutOption")) is not None
        and parse_exercise_type(hit.get("ExerciseStyle", hit.get("ContractType"))) is None
    )
    styles: dict[str, ExerciseType] = {}
    for batch in batched(pending, 100, strict=False):
        try:
            response = financial_contracts.Definitions(
                universe=[
                    financial_contracts.eti_option.Definition(instrument_code=ric)
                    for ric in batch
                ],
                fields=["InstrumentCode", "ExerciseStyle"],
            ).get_data(session=provider.session)
            if not response.is_success:
                logger.warning(f"LSEG exercise-style request failed for {len(batch):,} RICs")
                continue
            table = rename_columns(parse_raw_table(response.data.raw), {}, normalize=True)
            for ric, value in zip(
                table["instrument_code"], table["exercise_style"], strict=True
            ):
                if isinstance(ric, str) and (style := parse_exercise_type(value)) is not None:
                    styles[ric] = style
        except LDError as error:
            logger.warning(
                f"LSEG exercise-style request failed for {len(batch):,} RICs: {error}"
            )
    unresolved = pending.keys() - styles.keys()
    if unresolved:
        pass
        # logger.warning(
        #    f"LSEG exercise style unavailable or unsupported for {len(unresolved):,} RICs"
        # )
    return [
        hit | {"ExerciseStyle": styles[ric]}
        if isinstance(ric := hit.get("RIC"), str) and ric in styles
        else hit
        for hit in hits
    ]


def parse_listed_instrument(
    maturity: Maturity, hit: Mapping[str, object]
) -> Instrument | None:
    """
    Validate an eligible option quote against its stored maturity and exercise type.
    """

    side = parse_option_type(hit.get("CallPutOption"))
    if side is None:
        return None
    ric = hit.get("RIC")
    expiry = parse_date(hit.get("ExpiryDate"))
    if not isinstance(ric, str) or not ric.strip() or expiry is None:
        raise LsegSchemaError(f"Invalid option contract for {maturity.product.name}: {hit!r}")
    if expiry.date() != maturity.maturity_date:
        raise LsegSchemaError(f"Unexpected expiry for option {ric}: {expiry.date()}")
    try:
        strike = Decimal(str(hit.get("StrikePrice")))
    except InvalidOperation as error:
        raise LsegSchemaError(
            f"Invalid option strike for {ric}: {hit.get('StrikePrice')!r}"
        ) from error
    if strike.is_finite() and strike.is_zero():
        return None
    exercise_type = parse_exercise_type(hit.get("ExerciseStyle", hit.get("ContractType")))
    if exercise_type is None:
        return None
    currency = hit.get("Currency")
    return Instrument(
        maturity=maturity,
        strike=strike,
        option_type=side,
        exercise_type=exercise_type,
        currency=(currency.strip() or None) if isinstance(currency, str) else None,
        lseg_ric=ric,
    )


def resolve_option_rics(
    provider: LsegDataProvider[pl.DataFrame], instruments: pl.DataFrame
) -> pl.DataFrame:
    """
    Match stored instruments to currently indexed RICs by the terms of each option.
    """

    contracts: list[tuple[str, Date, str]] = []
    for (underlying_ric, maturity_date), group in instruments.group_by(
        "underlying_ric", "maturity_date", maintain_order=True
    ):
        if underlying_ric is None:
            continue
        by_terms = {
            (Decimal(row["strike"]), row["option_type"]): row
            for row in group.iter_rows(named=True)
        }
        quotes = provider.request_option_contracts(
            underlying_ric, maturity_date, maturity_date, exact_rics=True
        )[underlying_ric]
        matched: dict[str, tuple[bool, str]] = {}
        for hit in enrich_option_exercise_styles(provider, quotes):
            ric = hit.get("RIC")
            side = parse_option_type(hit.get("CallPutOption"))
            expiry = parse_date(hit.get("ExpiryDate"))
            if not isinstance(ric, str) or not ric.strip() or side is None or expiry is None:
                continue
            if expiry.date() != maturity_date:
                continue
            try:
                strike = Decimal(str(hit.get("StrikePrice")))
            except InvalidOperation:
                continue
            if not strike.is_finite() or strike <= 0:
                continue
            row = by_terms.get((strike, side))
            if row is None:
                continue
            currency = hit.get("Currency")
            style = parse_exercise_type(hit.get("ExerciseStyle", hit.get("ContractType")))
            if (
                isinstance(currency, str)
                and currency.strip()
                and row["currency"] is not None
                and currency.strip() != row["currency"]
            ):
                continue
            if style is not None and style != row["exercise_type"]:
                continue
            identifier = row["instrument_id"]
            quote = (hit.get("ContractType") != "Standard", ric.strip())
            matched[identifier] = min(quote, matched.get(identifier, quote))
        contracts.extend(
            (identifier, maturity_date, ric) for identifier, (_, ric) in matched.items()
        )

    return pl.DataFrame(
        contracts,
        schema={"instrument_id": pl.String, "maturity_date": pl.Date, "ric": pl.String},
        orient="row",
    )


def request_option_price_observations(
    provider: LsegDataProvider[pl.DataFrame],
    rics: tuple[str, ...],
    field: str,
    column: str,
    start_date: Date,
    end_date: Date,
) -> dict[str, list[object]]:
    """
    Recover available observations when LSEG rejects a batch with error 416.
    """

    result: dict[str, list[object]] = {"date": [], "asset": [], column: []}
    pending = [rics]
    unavailable = 0
    while pending:
        batch = pending.pop()
        try:
            data = provider.request_timeseries_fields(
                batch, {field: column}, start_date, end_date
            )
        except LDError as error:
            response = getattr(error, "response", None)
            codes = extract_lseg_error_codes(getattr(response, "errors", ()))
            if error.code != 416 or codes - {416}:
                raise
            if len(batch) == 1:
                unavailable += 1
                continue
            if batch == rics:
                logger.warning(
                    f"Retrying LSEG {field} in smaller groups for {len(batch)} RICs"
                )
            midpoint = len(batch) // 2
            pending.extend((batch[midpoint:], batch[:midpoint]))
        else:
            for name, values in result.items():
                values.extend(data[name])

    if unavailable:
        logger.warning(f"LSEG {field} unavailable for {unavailable} of {len(rics)} RICs")
    return result


def pull_option_prices(
    provider: LsegDataProvider[pl.DataFrame],
    contracts: pl.DataFrame,
    start_date: Date,
    end_date: Date,
    batch_size: int,
    *,
    price_fields: Mapping[str, str] = OPTION_PRICE_FIELDS,
    supplemental_fields: Mapping[str, str] = OPTION_SUPPLEMENTAL_FIELDS,
) -> pl.DataFrame:
    """
    Pull daily option prices and available supplemental fields for discovered RICs.
    """

    value_columns = {
        name: pl.Float64 for name in (*price_fields.values(), *supplemental_fields.values())
    }
    schema = {"date": pl.Date, "instrument_id": pl.String, "ric": pl.String, **value_columns}
    batches: list[pl.DataFrame] = []
    adapter = PolarsAdapter()
    total_batches = (contracts.height + batch_size - 1) // batch_size
    ric_batches = batched(contracts["ric"].to_list(), batch_size, strict=False)
    for batch_number, batch in enumerate(ric_batches, start=1):
        logger.info(f"Downloading option price batch {batch_number:,} of {total_batches:,}")
        fields = [
            request_option_price_observations(
                provider, batch, field, column, start_date, end_date
            )
            for field, column in price_fields.items()
        ]
        for field, column in supplemental_fields.items():
            try:
                data = request_option_price_observations(
                    provider, batch, field, column, start_date, end_date
                )
            except (LDError, LsegSchemaError) as error:
                logger.warning(
                    f"LSEG {field} request failed for {len(batch)} RICs starting at "
                    f"{batch[0]}: {error}"
                )
                data = {"date": [], "asset": [], column: []}
            fields.append(data)
        prices = adapter.shape_raw_data(join_timeseries(fields), index=("date", "asset"))
        batches.append(
            prices.with_columns(
                pl.col(*value_columns).cast(pl.Float64), pl.col("date").cast(pl.Date)
            )
        )

    if not batches:
        return pl.DataFrame(schema=schema)
    prices = pl.concat(batches).rename({"asset": "ric"})
    joined = prices.join(
        contracts.select("ric", "instrument_id", "maturity_date"),
        on="ric",
        how="left",
        validate="m:1",
    )
    if joined["instrument_id"].null_count():
        raise LsegSchemaError("LSEG returned prices for RICs outside the option catalog")
    observations = joined.filter(
        pl.col("date").is_between(start_date, end_date)
        & (pl.col("date") <= pl.col("maturity_date"))
    ).select(*schema)
    if observations.select("date", "instrument_id", "ric").is_duplicated().any():
        raise LsegSchemaError(
            "LSEG returned multiple daily observations for an option contract"
        )
    return observations.sort("date", "instrument_id", "ric")


def write_option_table(
    postgres: PostgresProvider[pl.DataFrame],
    table: PostgresTable,
    frame: pl.DataFrame,
    keys: Sequence[str],
    *,
    immutable_columns: Sequence[str] = (),
) -> int:
    """
    Upsert one dataset and require every row to pass PostgreSQL validation.
    """

    result = postgres.insert_dataframe_into_table(
        table,
        frame,
        drop_unknown_columns=False,
        conflict_columns=keys,
        preserve_null_columns=frame.columns,
        immutable_columns=immutable_columns,
    )
    if result.rejected_rows:
        raise ValueError(
            f"{table.qualified_name}: {len(result.rejected_rows):,} rejected rows "
            f"(first five: {result.rejected_rows[:5]})"
        )
    return result.inserted


def write_option_reference_prices(
    postgres: PostgresProvider[pl.DataFrame], prices: pl.DataFrame
) -> int:
    """
    Write finite positive option closes to the instrument's reference-price series.
    """

    closes = prices.filter(pl.col("close").is_finite() & (pl.col("close") > 0)).select(
        "date", "instrument_id", pl.col("close").alias("ref_price")
    )
    if closes.is_empty():
        return 0
    return write_option_table(
        postgres,
        tables_registry.OptionReferencePrices_Table,
        closes,
        ("date", "instrument_id"),
    )


def reconcile_catalog_ids(
    incoming: pl.DataFrame, stored: pl.DataFrame, id_column: str, keys: Sequence[str]
) -> dict[str, str]:
    """
    Resolve incoming UUIDs to the UUIDs stored under the same natural keys.
    """

    stored_ids = {row[:-1]: row[-1] for row in stored.select(*keys, id_column).iter_rows()}
    return {
        row[-1]: stored_ids[row[:-1]] for row in incoming.select(*keys, id_column).iter_rows()
    }
