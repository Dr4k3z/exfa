from argparse import ArgumentParser, Namespace
from collections.abc import Iterable
from datetime import date as Date
from math import isfinite
from uuid import UUID

import polars as pl
from lseg.data.content import historical_pricing

from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import RefData
from exfa.provider import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.provider.lseg_payload import iter_lseg_payloads
from exfa.provider.option_quotes import write_option_table
from exfa.utils.dates import get_last_trading_day
from exfa.utils.logger import logger

LSEG_REF_DATA_FIELDS = {
    # Market Prices
    "OPEN_PRC": "open_price",
    "TRDPRC_1": "close_price",
    "HIGH_1": "high_price",
    "LOW_1": "low_price",
    "BID": "bid",
    "ASK": "ask",
    "MID_PRICE": "mid_price",
    "BID_INDCTV": "bid_indicative",
    "ASK_INDCTV": "ask_indicative",
    "THEO_VALUE": "theo",
    # Volatilities
    "IMP_VOLT": "implied_volatility",
    "IMP_VOLTA": "implied_volatility_ask",
    "IMP_VOLTB": "implied_volatility_bid",
    # Greeks
    "DELTA": "delta",
    "GAMMA": "gamma",
    "VEGA": "vega",
    "THETA": "theta",
    "RHO": "rho",
    # Trading Activity
    "ACVOL_UNS": "volume",
    "OPINT_1": "open_interest",
    "PCTCHNG": "percentage_px_change",
    "NETCHNG_1": "net_absolute_px_change",
}


def fetch_option_data(
    provider: LsegDataProvider[pl.DataFrame],
    instrument_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
) -> list[RefData]:
    logger.info(
        f"Fetching reference data for {len(instrument_ids)} instruments from {start_date} to {end_date}"
    )

    response = historical_pricing.summaries.Definition(
        universe=list(instrument_ids), start=start_date, end=end_date
    ).get_data(session=provider.session)
    if not response.is_success:
        raise RuntimeError(f"LSEG request failed: {response.errors}")

    observations: list[RefData] = []
    retained_rics: set[str] = set()
    skipped_without_volatility = 0

    for payload in iter_lseg_payloads(response.data.raw):
        if (status := payload.get("status")) is not None:
            logger.warning(f"LSEG returned status: {status}")
        if not payload.get("data"):
            logger.warning(f"No data returned for {payload.get('universe')}")
            continue

        ric = payload["universe"]["ric"]
        instrument_id = instrument_ids[ric]

        headers = [header["name"] for header in payload["headers"]]
        for row in payload["data"]:
            values = dict(zip(headers, row, strict=True))
            raw_date = values["DATE"]
            if not isinstance(raw_date, str):
                raise TypeError(f"Invalid raw_date format! Required `str` got {type(raw_date)}")

            date = Date.fromisoformat(raw_date)
            if not start_date <= date <= end_date:
                continue
            if values.get("IMP_VOLT") is None:
                skipped_without_volatility += 1
                continue
            observation = RefData.model_validate(
                {
                    "date": date,
                    "instrument_id": instrument_id,
                    **{name: values.get(field) for field, name in LSEG_REF_DATA_FIELDS.items()},
                }
            )

            volatility = observation.implied_volatility
            if volatility is None or not isfinite(volatility):
                skipped_without_volatility += 1
                continue
            observations.append(observation)
            retained_rics.add(ric)

    logger.info(
        f"Kept {len(observations):,} observations with implied volatility "
        f"for {len(retained_rics):,}/{len(instrument_ids):,} instruments. "
        f"Skipped {skipped_without_volatility:,} dated rows without finite implied volatility."
    )
    return observations


def load_instrument_ids(product_name: str, maturity_date: Date) -> dict[str, UUID]:
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products(product_name)
        maturity_ids = provider.find_maturities(
            product_ids, min_maturity_date=maturity_date, max_maturity_date=maturity_date
        )
        instruments = provider.get_instruments(maturity_ids=maturity_ids)

    result: dict[str, UUID] = {}
    contracts = instruments.filter(pl.col("lseg_ric").is_not_null())
    for ric, instrument_id in contracts.select("lseg_ric", "instrument_id").iter_rows():
        result[ric] = UUID(str(instrument_id))
    return result


def ref_data_to_dataframe(
    observations: Iterable[RefData],
) -> pl.DataFrame:
    records = [
        {
            **observation.to_db_row(),
            "instrument_id": str(observation.instrument_id),
        }
        for observation in observations
    ]

    return pl.from_dicts(
        records,
        schema=RefData.polars_schema(),
    )


def parse_args() -> Namespace:
    arg_parser = ArgumentParser()
    arg_parser.add_argument("--product")
    arg_parser.add_argument("--maturity-date", type=Date.fromisoformat)
    arg_parser.add_argument("--start-date", type=Date.fromisoformat, default=None)
    arg_parser.add_argument("--end-date", type=Date.fromisoformat, default=None)
    return arg_parser.parse_args()


def main() -> None:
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

    instrument_ids = load_instrument_ids(args.product, args.maturity_date)

    with LsegDataProvider(adapter=PolarsAdapter()) as provider:
        observations = fetch_option_data(provider, instrument_ids, start_date, end_date)
    if not observations:
        logger.warning(
            f"No observations with implied volatility for time period {start_date} - {end_date}"
        )
        return

    data = ref_data_to_dataframe(observations)
    table = tables_registry.OptionReferenceData_Table
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        saved = write_option_table(provider, table, data, ("instrument_id", "date"))
    logger.info(f"Upserted {saved:,} observations in {table.qualified_name}")


if __name__ == "__main__":
    main()
