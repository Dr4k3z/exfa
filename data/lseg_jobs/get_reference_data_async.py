from __future__ import annotations

import asyncio
from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import date as Date
from datetime import timedelta as TimeDelta
from math import ceil
from time import perf_counter
from uuid import UUID

import httpx
from lseg.data.errors import LDError
from pydantic import ValidationError

from exfa.config import TradingCalendar
from exfa.data_model import RefData, ref_data_to_dataframe
from exfa.provider import LsegDataProvider, PostgresProvider
from exfa.provider.lseg.lseg_provider import HistoricalRequest, HistoricalResult
from exfa.provider.postgres_provider import InsertResult
from exfa.utils.dates import get_last_trading_day
from exfa.utils.logger import logger

type Window = tuple[UUID, str, Date, Date]


@dataclass
class Batch:
    observations: list[RefData] = field(default_factory=list)
    completed: list[Window] = field(default_factory=list)


@dataclass
class Stats:
    latencies: list[float] = field(default_factory=list)
    empty: int = 0
    failed: int = 0
    invalid: int = 0
    missing_volatility: int = 0
    saved: int = 0
    rejected: int = 0
    write_seconds: float = 0


def iter_requests(windows: list[Window]) -> Iterator[HistoricalRequest[UUID]]:
    """
    Keep daily requests below the interday row limit even for long backfills.
    """

    for instrument_id, ric, first, last in windows:
        while (last - first).days >= 2500:
            end = first + TimeDelta(days=2499)
            yield HistoricalRequest(instrument_id, ric, first, end)
            first = end + TimeDelta(days=1)
        yield HistoricalRequest(instrument_id, ric, first, last)


def parse_observations(result: HistoricalResult[UUID], stats: Stats) -> Batch:
    request = result.request
    stats.latencies.append(result.elapsed)
    batch = Batch()
    payload = result.payload
    if payload is None:
        stats.failed += 1
        logger.error(
            f"{request.ric} {request.start_date} to {request.end_date} failed {result.error}"
        )
        return batch

    if not payload.data:
        stats.empty += 1
    invalid = 0
    for record in payload.iter_records():
        try:
            observation = RefData.model_validate({**record, "instrument_id": request.key})
        except ValidationError as error:
            invalid += 1
            logger.debug(f"Invalid observation for {request.ric} {error}")
            continue
        if observation.implied_volatility is None:
            stats.missing_volatility += 1
        elif request.start_date <= observation.date <= request.end_date:
            batch.observations.append(observation)

    if invalid:
        stats.invalid += invalid
        logger.warning(
            f"{request.ric} had {invalid} invalid observations, leaving interval open"
        )
    else:
        # Today's daily summary can still change.
        last = min(request.end_date, Date.today() - TimeDelta(days=1))
        if last >= request.start_date:
            batch.completed.append((request.key, request.ric, request.start_date, last))
    return batch


async def produce_observations(
    provider: LsegDataProvider,
    windows: list[Window],
    queue: asyncio.Queue[Batch | None],
    stats: Stats,
) -> Exception | None:
    results = provider.iter_historical_payloads_async(
        iter_requests(windows), RefData.lseg_fields()
    )
    try:
        async with aclosing(results):
            async for result in results:
                await queue.put(parse_observations(result, stats))
    except (LDError, httpx.HTTPError, TimeoutError) as error:
        # Let the writer commit completed intervals before propagating a fatal failure.
        await queue.put(None)
        return error
    await queue.put(None)
    return None


def write_batch(postgres: PostgresProvider, batch: Batch) -> InsertResult:
    return postgres.save_reference_batch(
        ref_data_to_dataframe(batch.observations), batch.completed
    )


async def persist_observations(
    postgres: PostgresProvider,
    queue: asyncio.Queue[Batch | None],
    batch_size: int,
    stats: Stats,
) -> None:
    """
    Flush at the row threshold or after five seconds, keeping each interval atomic.
    """

    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as writer:
        while True:
            pending = Batch()
            deadline = loop.time() + 5
            finished = False
            while (
                len(pending.observations) < batch_size and len(pending.completed) < batch_size
            ):
                try:
                    async with asyncio.timeout_at(deadline):
                        item = await queue.get()
                except TimeoutError:
                    break
                if item is None:
                    finished = True
                    break
                pending.observations.extend(item.observations)
                pending.completed.extend(item.completed)
                if loop.time() >= deadline:
                    break

            if pending.observations or pending.completed:
                started = perf_counter()
                result = await loop.run_in_executor(writer, write_batch, postgres, pending)
                stats.write_seconds += perf_counter() - started
                stats.saved += result.inserted
                stats.rejected += len(result.rejected_rows)
                for row in result.rejected_rows:
                    observation = pending.observations[row.position]
                    logger.error(
                        f"Rejected {observation.instrument_id} {observation.date} {row.reason}"
                    )
                logger.info(
                    f"Upserted {stats.saved:,} rows after {len(stats.latencies):,} requests"
                )
            if finished:
                return


async def process_reference_data(
    postgres: PostgresProvider,
    windows: list[Window],
    args: Namespace,
) -> None:
    started = perf_counter()
    stats = Stats()
    queue: asyncio.Queue[Batch | None] = asyncio.Queue(maxsize=args.max_concurrency * 2)
    async with (
        LsegDataProvider(
            max_concurrency=args.max_concurrency,
            requests_per_second=args.requests_per_second,
            max_retries=args.max_retries,
        ) as provider,
        asyncio.TaskGroup() as group,
    ):
        producer = group.create_task(produce_observations(provider, windows, queue, stats))
        group.create_task(persist_observations(postgres, queue, args.write_batch_size, stats))

    elapsed = perf_counter() - started
    count = len(stats.latencies)
    p95 = sorted(stats.latencies)[ceil(count * 0.95) - 1] if count else 0
    logger.info(
        f"{count:,} requests in {elapsed:.2f}s, {(count - stats.failed) / elapsed:.2f} successful/s, "
        f"p95 {p95:.2f}s, {provider.retries} retries, {provider.throttles} throttles, {stats.empty} empty, {stats.failed} failed, "
        f"{stats.invalid} invalid, {stats.missing_volatility} missing volatility, "
        f"{stats.saved:,} upserts in {stats.write_seconds:.2f}s, {stats.rejected} rejected"
    )
    if (error := producer.result()) is not None:
        raise error
    if stats.failed or stats.rejected or stats.invalid:
        raise RuntimeError("Incomplete ingestion. Rerun to retry uncovered intervals.")


def parse_args(
    product: str | None = None,
    start_date: Date | None = None,
    end_date: Date | None = None,
    *,
    require_product: bool = False,
) -> Namespace:
    parser = ArgumentParser(description="Ingest daily option reference data from LSEG.")
    parser.add_argument(
        "--product",
        default=product,
        required=require_product,
        help="Exact catalog product name",
    )
    parser.add_argument("--maturity-date", type=Date.fromisoformat)
    parser.add_argument("--rics", nargs="+", help="Restrict retrieval to these catalog RICs")
    parser.add_argument("--start-date", type=Date.fromisoformat, default=start_date)
    parser.add_argument("--end-date", type=Date.fromisoformat, default=end_date)
    parser.add_argument(
        "--write-batch-size",
        "--batch-size",
        type=int,
        default=10_000,
        help="Target number of observations per database flush",
    )
    parser.add_argument("--max-concurrency", type=int, default=8)
    parser.add_argument("--requests-per-second", type=float, default=4)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--refresh", action="store_true", help="Refetch covered intervals")
    args = parser.parse_args()
    if args.write_batch_size < 1 or args.max_concurrency < 1 or args.max_retries < 0:
        parser.error("Batch size and concurrency must be positive and retries nonnegative")
    if not 0 < args.requests_per_second < float("inf"):
        parser.error("Request rate must be finite and positive")
    args.start_date = args.start_date or get_last_trading_day(TradingCalendar.NASDAQ, n_last=2)
    args.end_date = args.end_date or get_last_trading_day(TradingCalendar.NASDAQ)
    if args.end_date < args.start_date:
        parser.error("End date must be on or after start date")
    return args


def main(args: Namespace | None = None) -> None:
    args = args or parse_args()
    with PostgresProvider() as postgres:
        windows = postgres.find_reference_windows(
            args.start_date,
            args.end_date,
            product=args.product,
            maturity_date=args.maturity_date,
            rics=args.rics,
            refresh=args.refresh,
        )
        if not windows:
            logger.info("No eligible reference data windows")
            return
        logger.info(
            f"Fetching {len(windows):,} intervals from {args.start_date} to {args.end_date}"
        )
        asyncio.run(process_reference_data(postgres, windows, args))


if __name__ == "__main__":
    main()
