from __future__ import annotations

from argparse import ArgumentParser, Namespace
from datetime import date as Date

from exfa import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.config import tables_registry
from exfa.provider.option_quotes import (
    OPTION_CLOSE_FIELDS,
    pull_option_prices,
    resolve_option_rics,
    write_option_reference_prices,
)
from exfa.utils import get_last_business_date, logger


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Load daily LSEG closes for stored option instruments."
    )

    parser.add_argument("--product", help="Exact product name in PostgreSQL, for example AAPL")
    parser.add_argument(
        "--maturity-date",
        "--maturity",
        type=Date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="Exact maturity date in PostgreSQL",
    )
    parser.add_argument("--start-date", type=Date.fromisoformat)
    parser.add_argument("--end-date", type=Date.fromisoformat)
    parser.add_argument(
        "--batch-size", type=int, default=25, help="RICs per LSEG price request"
    )

    args = parser.parse_args()
    if (
        args.start_date is not None
        and args.end_date is not None
        and args.end_date < args.start_date
    ):
        parser.error("--end-date must be on or after --start-date.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    return args


def main() -> None:
    args = parse_args()

    start = args.start_date or args.end_date or get_last_business_date()
    end = args.end_date or start

    table = tables_registry.OptionReferencePrices_Table
    with PostgresProvider(adapter=PolarsAdapter()) as postgres:
        product_ids = (
            postgres.find_products(args.product) if args.product is not None else None
        )
        if product_ids == []:
            logger.warning(f"No stored product named {args.product!r}")
            return
        maturity_ids = None
        if product_ids is not None or args.maturity_date is not None:
            maturity_ids = postgres.find_maturities(
                product_ids,
                min_maturity_date=args.maturity_date or start,
                max_maturity_date=args.maturity_date,
            )
        instruments = postgres.get_instruments(
            maturity_ids=maturity_ids, min_maturity_date=start
        )
        if instruments.is_empty():
            logger.info("No stored option instruments match the filters and pricing dates")
            return
        with LsegDataProvider(adapter=PolarsAdapter()) as provider:
            contracts = resolve_option_rics(provider, instruments)
            if contracts.is_empty():
                return
            prices = pull_option_prices(
                provider,
                contracts,
                start,
                end,
                args.batch_size,
                price_fields=OPTION_CLOSE_FIELDS,
                supplemental_fields={},
            )
        with postgres.connection.transaction():
            saved = write_option_reference_prices(postgres, prices)
    logger.info(f"Upserted {saved:,} daily option observations in {table.qualified_name}")


if __name__ == "__main__":
    main()
