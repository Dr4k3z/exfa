import asyncio
from argparse import ArgumentParser, Namespace
from datetime import date as Date
from itertools import batched
from uuid import UUID

import polars as pl
from httpx import TimeoutException
from lseg.data.errors import LDError
from pydantic import ValidationError

from exfa.config import TradingCalendar, tables_registry
from exfa.data_model import RefData, ref_data_to_dataframe
from exfa.provider import LsegDataProvider, PolarsAdapter, PostgresProvider
from exfa.utils.dates import get_last_trading_day
from exfa.utils.logger import logger

DEFAULT_BATCH_SIZE = 100
DEFAULT_MAX_CONCURRENCY = 5
MAX_REQUEST_ATTEMPTS = 3


async def fetch_option_data(
    provider: LsegDataProvider,
    instrument_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
) -> list[RefData]:
    payloads = await provider.request_historical_payloads_async(
        universe=list(instrument_ids),
        fields=RefData.lseg_fields(),
        start_date=start_date,
        end_date=end_date,
    )

    observations: list[RefData] = []
    rejected = 0

    for payload in payloads:
        instrument_id = instrument_ids[payload.ric]

        for record in payload.iter_records():
            try:
                observation = RefData.model_validate(
                    {
                        **record,
                        "instrument_id": instrument_id,
                    }
                )
            except ValidationError as error:
                rejected += 1
                logger.debug(f"Invalid observation for {payload.ric}: {error}")
                continue

            if start_date <= observation.date <= end_date:
                observations.append(observation)

    logger.debug(
        f"Retrieved {len(observations):,} valid observations "
        f"for {len(instrument_ids):,} requested instruments. "
        f"Rejected {rejected:,} observations."
    )

    return observations


def load_instrument_ids(product_name: str, maturity_date: Date) -> dict[str, UUID]:
    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        product_ids = provider.find_products(product_name)
        maturity_ids = provider.find_maturities(
            product_ids, min_maturity_date=maturity_date, max_maturity_date=maturity_date
        )
        instruments = provider.get_instruments(maturity_ids=maturity_ids)

    contracts = instruments.filter(pl.col("lseg_ric").is_not_null())

    result: dict[str, UUID] = {}
    for ric, instrument_id in contracts.select("lseg_ric", "instrument_id").iter_rows():
        result[ric] = UUID(str(instrument_id))

    return result


def write_ref_data_to_postgres(df: pl.DataFrame) -> int:
    table = tables_registry.OptionReferenceData_Table

    with PostgresProvider(adapter=PolarsAdapter()) as provider:
        result = provider.insert_dataframe_into_table(
            table,
            df,
            drop_unknown_columns=False,
            conflict_columns=("instrument_id", "date"),
            preserve_null_columns=df.columns,
        )

    logger.info(
        f"Upserted {result.inserted:,} observations "
        f"in {table.qualified_name}. "
        f"{len(result.rejected_rows):,} have been rejected."
    )

    return result.inserted


async def process_option_batches(
    provider: LsegDataProvider,
    instrument_ids: dict[str, UUID],
    start_date: Date,
    end_date: Date,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
) -> int:
    if batch_size < 1:
        raise ValueError("Batch size must be positive")

    if max_concurrency < 1:
        raise ValueError("Maximum concurrency must be positive")

    num_batches = (len(instrument_ids) + batch_size - 1) // batch_size

    batches = enumerate(batched(instrument_ids.items(), batch_size, strict=False), start=1)

    # LSEG runs every RIC in a multi-instrument historical request concurrently.
    request_slots = asyncio.Semaphore(max_concurrency)
    write_lock = asyncio.Lock()
    failures: list[Exception] = []

    async def fetch_instrument(batch_id: int, ric: str, instrument_id: UUID) -> list[RefData]:
        attempt = 1
        try:
            while True:
                try:
                    async with request_slots:
                        return await fetch_option_data(
                            provider=provider,
                            instrument_ids={ric: instrument_id},
                            start_date=start_date,
                            end_date=end_date,
                        )
                except TimeoutException as error:
                    if attempt == MAX_REQUEST_ATTEMPTS:
                        raise
                    delay = 2 ** (attempt - 1)
                    logger.warning(
                        f"Batch {batch_id}: {ric} hit {type(error).__name__} on attempt "
                        f"{attempt}/{MAX_REQUEST_ATTEMPTS}. Retrying in {delay}s."
                    )
                    await asyncio.sleep(delay)
                    attempt += 1
                except LDError as error:
                    if str(error.code) != "TSCC.QS.UserNotPermission.92000":
                        raise
                    logger.warning(f"Batch {batch_id}: LSEG denied access to {ric}.")
                    return []
        except Exception as error:  # noqa: BLE001 - Report request failures after all batches finish.
            error.add_note(f"Batch {batch_id}: fetching {ric}")
            failures.append(error)
            return []

    async def worker() -> int:
        saved = 0

        for batch_id, batch in batches:
            logger.info(
                f"Processing batch {batch_id}/{num_batches} ({len(batch)} instruments)"
            )

            results = await asyncio.gather(
                *(
                    fetch_instrument(batch_id, ric, instrument_id)
                    for ric, instrument_id in batch
                )
            )
            observations = [observation for result in results for observation in result]

            if not observations:
                logger.warning(f"Batch {batch_id}/{num_batches}: no valid observations")
                continue

            try:
                data = ref_data_to_dataframe(observations)
                async with write_lock:
                    inserted = await asyncio.to_thread(write_ref_data_to_postgres, data)
            except Exception as error:  # noqa: BLE001 - Report write failures after all batches finish.
                error.add_note(f"Batch {batch_id}: writing {len(observations)} observations")
                failures.append(error)
                continue

            saved += inserted
            logger.info(f"Completed batch {batch_id}/{num_batches} with {inserted:,} upserts.")

        return saved

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(worker()) for _ in range(min(max_concurrency, num_batches))]

    saved = sum(task.result() for task in tasks)
    if failures:
        raise ExceptionGroup(
            f"Finished all batches with {saved:,} upserts. Failure count is {len(failures):,}.",
            failures,
        )
    return saved


def parse_args() -> Namespace:
    parser = ArgumentParser()

    parser.add_argument("--product", type=str, required=True)
    parser.add_argument("--maturity-date", type=Date.fromisoformat)
    parser.add_argument("--start-date", type=Date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of contracts grouped into each PostgreSQL write",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help="Maximum number of simultaneous LSEG requests",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.max_concurrency < 1:
        parser.error("--max-concurrency must be positive")

    return args


async def main() -> None:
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

    instrument_ids = await asyncio.to_thread(
        load_instrument_ids, args.product, args.maturity_date
    )
    if not instrument_ids:
        logger.warning(
            f"No instruments found for {args.product} with maturity {args.maturity_date}"
        )
        return

    logger.info(
        f"Fetching reference data for {len(instrument_ids):,} "
        f"instruments from {start_date} to {end_date}. "
        f"Batch size: {args.batch_size}. "
        f"Maximum concurrency: {args.max_concurrency}."
    )

    async with LsegDataProvider(max_concurrency=args.max_concurrency) as provider:
        saved = await process_option_batches(
            provider=provider,
            instrument_ids=instrument_ids,
            start_date=start_date,
            end_date=end_date,
            batch_size=args.batch_size,
            max_concurrency=args.max_concurrency,
        )
    logger.info(f"Completed reference data ingestion: {saved:,} upserted observations ")


if __name__ == "__main__":
    asyncio.run(main())
