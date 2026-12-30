from argparse import ArgumentParser, Namespace
from datetime import date as Date
from uuid import UUID

from pydantic import ValidationError
lazy import polars as pl

from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import EquityPrice, equity_price_to_dataframe
from exfa.provider import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.utils import get_last_trading_day, logger


def fetch_historical_prices(
    provider: LsegDataProvider[pl.DataFrame],
    product_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
) -> list[EquityPrice]:
    payloads = provider.request_historical_payloads(
        universe=list(product_ids),
        fields=EquityPrice.lseg_fields(),
        start_date=start_date,
        end_date=end_date,
    )

    observations: list[EquityPrice] = []
    rejected = 0

    for payload in payloads:
        product_id = product_ids.get(payload.ric, None)
        if product_id is None:
            logger.error(f"RIC {payload.ric} doesn't match any UUID")

        for record in payload.iter_records():
            try:
                observation = EquityPrice.model_validate({**record, "product_id": product_id})
            except ValidationError as error:
                rejected += 1
                logger.debug(f"Invalid observation for {payload.ric}: {error}")
                continue
            observations.append(observation)

    logger.info(
        f"Retrieved {len(observations):,} valid observations "
        f"for {len(product_ids):,} requested products. "
        f"Rejected {rejected:,} observations."
    )

    return observations


def load_product_ids(
    provider: PostgresProvider[pl.DataFrame], product_name: str | None
) -> dict[str, UUID]:
    product_ids = provider.find_products(product_name)
    products = provider.get_products(product_ids)

    products = products.filter(pl.col("underlying_ric").is_not_null())
    return {
        ric: product_id
        for ric, product_id in products.select("underlying_ric", "product_id").iter_rows()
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
        product_ids = load_product_ids(postgres_provider, args.products)

        with LsegDataProvider(adapter=PolarsAdapter()) as lseg_provider:
            equity_prices = fetch_historical_prices(
                lseg_provider, product_ids, start_date, end_date
            )

        df = equity_price_to_dataframe(equity_prices)
        postgres_provider.insert_dataframe_into_table(
            tables_registry.LSEG_EquityPrices_Table, df, conflict_columns=("date", "product_id")
        )
