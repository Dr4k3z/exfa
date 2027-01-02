from __future__ import annotations

import os
import re
import warnings
from collections.abc import AsyncGenerator, Iterable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC
from datetime import date as Date
from datetime import datetime as DateTime
from datetime import timedelta as TimeDelta
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from itertools import batched
from math import isfinite
from time import perf_counter
from typing import TYPE_CHECKING, Any, Self, cast, overload

import httpx
import lseg.data as ld
from lseg.data.content import fundamental_and_reference, historical_pricing, search
from lseg.data.content.historical_pricing import Intervals
from lseg.data.errors import EndpointError, LDError, SessionError
from lseg.data.session import Session
from pydantic import ValidationError
lazy import pandas as pd
lazy from lseg.data.content.ipa import financial_contracts

from exfa.config import normalize_lseg_assets
from exfa.data_model.products import Product
from exfa.provider.adapters import Adapter, PandasAdapter
from exfa.utils import log_method
from exfa.utils.logger import logger

from .content_layer import ContentDefinition, ContentExecutor, ContentResponse
from .errors import LsegSchemaError
from .payload import (
    HistoricalPayload,
    Payload,
    ReferencePayload,
    SearchPayload,
    iter_payloads,
    iter_raw_payloads,
)

if TYPE_CHECKING:
    from exfa.data_model.utils import ExerciseType, OptionType


class PriceField(StrEnum):
    CLOSE = "TRDPRC_1"
    HIGH = "HIGH_1"
    LOW = "LOW_1"
    BID = "BID"
    ASK = "ASK"
    VWAP = "VWAP"
    VOLUME = "ACVOL_UNS"
    TURNOVER = "TRNOVR_UNS"


DEFAULT_MAX_MATURITIES = 15
DEFAULT_LOOKBACK_DAYS = 14

UNDERLYING_QUOTE_FIELDS = {
    "ExchangeName": "market_venue",
    "RCSAssetCategoryLeaf": "asset_type",
    "RCSCurrencyLeaf": "underlying_currency",
}


@dataclass(frozen=True, slots=True)
class LsegConfig:
    app_key: str | None = None
    session_name: str | None = None
    config_name: str | None = None

    @classmethod
    def from_env(cls) -> LsegConfig:
        return cls(
            app_key=os.getenv("LSEG_APP_KEY"),
            session_name=os.getenv("LSEG_SESSION_NAME"),
            config_name=os.getenv("LSEG_CONFIG_NAME"),
        )


@dataclass(frozen=True, slots=True)
class HistoricalRequest[T]:
    key: T
    ric: str
    start_date: Date
    end_date: Date


@dataclass(frozen=True, slots=True)
class HistoricalResult[T]:
    request: HistoricalRequest[T]
    elapsed: float
    payload: HistoricalPayload | None = None
    error: Exception | None = None


class LsegDataProvider[T = pd.DataFrame]:
    """
    LSEG ingestion client with a stable time-series contract.

    All methods construct output through the selected adapter. Historical data
    has sorted, unique (date, asset) keys: a pandas MultiIndex by default, or
    ordinary columns with PolarsAdapter. SDK pandas builders are never accessed.
    """

    @overload
    def __init__(
        self,
        config: LsegConfig | None = None,
        adapter: None = None,
        verbose: bool = False,
        max_concurrency: int = 5,
        requests_per_second: float | None = None,
        max_retries: int = 0,
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: LsegConfig | None = None,
        *,
        adapter: Adapter[T],
        verbose: bool = False,
        max_concurrency: int = 5,
        requests_per_second: float | None = None,
        max_retries: int = 0,
    ) -> None: ...

    def __init__(
        self,
        config: LsegConfig | None = None,
        adapter: Adapter[T] | None = None,
        verbose: bool = False,
        max_concurrency: int = 5,
        requests_per_second: float | None = None,
        max_retries: int = 0,
    ) -> None:
        self.config = config if config is not None else LsegConfig.from_env()
        self._session: Session | None = None
        self._adapter = adapter if adapter is not None else cast(Adapter[T], PandasAdapter())
        self._executor = ContentExecutor(max_concurrency, requests_per_second, max_retries)
        self._verbose = verbose

    def open(self) -> Self:
        if self._session is None:
            self._session = ld.open_session(
                name=self.config.session_name,
                app_key=self.config.app_key,
                config_name=self.config.config_name,
            )
        return self

    def close(self) -> None:
        if self._session is not None:
            self._executor.reset()
            self._session.close()
            self._session = None

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self.open()

    async def __aexit__(self, *_exc_info: object) -> None:
        self.close()

    @property
    def session(self) -> Session:
        if self._session is None:
            raise RuntimeError("Use the provider as a context manager or call open().")
        return self._session

    @property
    def verbose(self) -> bool:
        return self._verbose

    @staticmethod
    def _parse_response[P: Payload](
        response: ContentResponse, payload_type: type[P]
    ) -> list[P]:
        if not response.is_success:
            raise EndpointError(message=f"LSEG request failed: {response.errors}")
        if bool(response.errors):
            if payload_type is not HistoricalPayload:
                raise EndpointError(message=f"LSEG request failed: {response.errors}")
            logger.warning(f"LSEG reported historical errors: {response.errors}")
        raw = response.data.raw
        if payload_type is SearchPayload:
            if not isinstance(raw, Mapping):
                raise LsegSchemaError("Invalid LSEG search response")
            try:
                return [payload_type.model_validate(dict(raw))]
            except ValidationError as error:
                raise LsegSchemaError("Invalid LSEG search response") from error
        return list(iter_payloads(raw, payload_type))

    def get_data[P: Payload](
        self, definition: ContentDefinition, payload_type: type[P]
    ) -> list[P]:
        response = self._executor.execute(definition, self.session)
        return self._parse_response(response, payload_type)

    async def get_data_async[P: Payload](
        self, defintion: ContentDefinition, payload_type: type[P]
    ) -> list[P]:
        response = await self._executor.execute_async(defintion, self.session)
        return self._parse_response(response, payload_type)

    @staticmethod
    def _historical_definition(
        universe: Sequence[str],
        start_date: Date,
        end_date: Date,
        fields: Sequence[str] | None = None,
        interval: str = Intervals.DAILY,
    ) -> ContentDefinition:
        if fields is None:
            return historical_pricing.summaries.Definition(
                universe=list(universe),
                interval=interval,
                start=start_date,
                end=end_date,
            )
        return historical_pricing.summaries.Definition(
            universe=list(universe),
            fields=list(fields),
            interval=interval,
            start=start_date,
            end=end_date,
        )

    @staticmethod
    def _reference_definition(
        assets: str | Sequence[str],
        fields: str | Sequence[str],
        parameters: str | dict[str, Any] | None = None,
    ) -> ContentDefinition:
        if isinstance(parameters, str):
            key, separator, value = parameters.partition("=")
            if not separator or not key.strip():
                raise ValueError("String parameters must contain a key=value pair")
            parameters = {key.strip(): value.strip()}

        return fundamental_and_reference.Definition(
            universe=LsegDataProvider.normalize_asset_names(assets),
            fields=[fields] if isinstance(fields, str) else list(fields),
            parameters=parameters,
        )

    @staticmethod
    def _search_definition(
        query: str | None,
        view: str | None,
        filter: str | None,
        select: str | Sequence[str] | None,
        order_by: str | None,
        top: int,
    ) -> ContentDefinition:
        if select is not None and not isinstance(select, str):
            select = ",".join(select)

        # The SDK defaults these optional strings to None but annotates them as str.
        return search.Definition(
            query=query,  # ty: ignore[invalid-argument-type]
            view=search.Views.SEARCH_ALL if view is None else view,
            filter=filter,  # ty: ignore[invalid-argument-type]
            select=select,  # ty: ignore[invalid-argument-type]
            order_by=order_by,  # ty: ignore[invalid-argument-type]
            top=top,
        )

    @staticmethod
    def normalize_asset_names(asset_names: str | Sequence[str]) -> list[str]:
        return normalize_lseg_assets(asset_names)

    def request_historical_payloads(
        self,
        universe: Sequence[str],
        start_date: Date,
        end_date: Date,
        fields: Sequence[str] | None = None,
        interval: str = Intervals.DAILY,
    ) -> list[HistoricalPayload]:
        definition = self._historical_definition(
            universe, start_date, end_date, fields, interval
        )
        return self.get_data(definition, HistoricalPayload)

    async def request_historical_payloads_async(
        self,
        universe: Sequence[str],
        start_date: Date,
        end_date: Date,
        fields: Sequence[str] | None = None,
        interval: str = Intervals.DAILY,
    ) -> list[HistoricalPayload]:
        definition = self._historical_definition(
            universe, start_date, end_date, fields, interval
        )
        return await self.get_data_async(definition, HistoricalPayload)

    @property
    def retries(self) -> int:
        return self._executor.retries

    @property
    def throttles(self) -> int:
        return self._executor.throttles

    async def iter_historical_payloads_async[K](
        self,
        requests: Iterable[HistoricalRequest[K]],
        fields: Sequence[str] | None = None,
        interval: str = Intervals.DAILY,
    ) -> AsyncGenerator[HistoricalResult[K]]:
        """
        Stream individual RIC outcomes, including empty responses and recoverable failures.
        """

        async def fetch(request: HistoricalRequest[K]) -> HistoricalResult[K]:
            definition = self._historical_definition(
                [request.ric], request.start_date, request.end_date, fields, interval
            )
            started = perf_counter()
            try:
                response = await self._executor.execute_async(definition, self.session)
                if not response.is_success or bool(response.errors):
                    raise LsegSchemaError(f"Historical request failed {response.errors}")
                records = list(iter_raw_payloads(response.data.raw))
                if len(records) != 1:
                    raise LsegSchemaError(
                        f"Expected one historical payload, received {len(records)}"
                    )
                payload = HistoricalPayload.model_validate(records[0])
                if payload.ric != request.ric or bool(payload.status):
                    raise LsegSchemaError(
                        f"Unexpected historical response {payload.ric} {payload.status}"
                    )
                return HistoricalResult(request, perf_counter() - started, payload)
            except SessionError:
                raise
            except (
                LDError,
                httpx.HTTPError,
                TimeoutError,
                ValidationError,
                LsegSchemaError,
            ) as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if str(status or getattr(error, "code", "")) in {"401", "403", "429"}:
                    raise
                return HistoricalResult(request, perf_counter() - started, error=error)

        async with aclosing(self._executor.iter_completed(fetch, requests)) as results:
            async for result in results:
                yield result

    def request_reference_payloads(
        self,
        assets: str | Sequence[str],
        fields: str | Sequence[str],
        parameters: dict[str, object] | str | None = None,
    ) -> list[ReferencePayload]:
        definition = self._reference_definition(assets, fields, parameters)
        return self.get_data(definition, ReferencePayload)

    async def request_reference_payloads_async(
        self,
        assets: str | Sequence[str],
        fields: str | Sequence[str],
        parameters: dict[str, object] | str | None = None,
    ) -> list[ReferencePayload]:
        # TODO: Check concurrency strategy
        definition = self._reference_definition(assets, fields, parameters)
        return await self.get_data_async(definition, ReferencePayload)

    def request_search_payloads(
        self,
        query: str | None = None,
        view: str | None = None,
        filter: str | None = None,
        select: str | Sequence[str] | None = None,
        *,
        order_by: str | None = None,
        top: int = 100,
    ) -> list[SearchPayload]:
        definition = self._search_definition(query, view, filter, select, order_by, top)
        return self.get_data(definition, SearchPayload)

    async def request_search_payloads_async(
        self,
        query: str | None = None,
        view: str | None = None,
        filter: str | None = None,
        select: str | Sequence[str] | None = None,
        *,
        order_by: str | None = None,
        top: int = 100,
    ) -> list[SearchPayload]:
        definition = self._search_definition(query, view, filter, select, order_by, top)
        return await self.get_data_async(definition, SearchPayload)

    def request_underlying_quotes(
        self, rics: str | Sequence[str]
    ) -> dict[str, list[dict[str, object]]]:
        names = [rics] if isinstance(rics, str) else rics
        quotes: dict[str, list[dict[str, object]]] = {ric.strip(): [] for ric in names}

        for batch in batched(quotes, 100, strict=False):
            escaped_rics = (ric.replace("'", "''") for ric in batch)
            filter_values = " ".join(f"'{ric}'" for ric in escaped_rics)
            (payload,) = self.request_search_payloads(
                filter=f"RIC in ({filter_values})",
                select=("RIC", *UNDERLYING_QUOTE_FIELDS),
                top=10_000,
            )
            if len(payload.hits) != payload.total:
                raise LsegSchemaError("Incomplete LSEG underlying search response")

            batch_quotes = set(batch)
            for hit in payload.hits:
                ric = hit.get("RIC")
                if not isinstance(ric, str) or ric not in batch_quotes:
                    raise LsegSchemaError(f"Unexpected RIC in LSEG underlying search: {ric!r}")
                quotes[ric].append(hit)

        return quotes

    def enrich_products(self, products: Sequence[Product]) -> list[Product]:
        """
        Populate omitted product metadata with LSEG Search labels.
        """

        metadata_fields = set(UNDERLYING_QUOTE_FIELDS.values())
        quotes = self.request_underlying_quotes(
            [
                product.underlying_ric
                for product in products
                if product.underlying_ric is not None
                and not metadata_fields.issubset(product.model_fields_set)
            ]
        )
        enriched = []
        for product in products:
            hits = quotes.get(product.underlying_ric or "", [])
            if not hits:
                enriched.append(product)
                continue
            data = product.model_dump(exclude_unset=True)
            for hit in hits:
                for source, field in UNDERLYING_QUOTE_FIELDS.items():
                    if field in product.model_fields_set:
                        continue
                    value = hit.get(source)
                    if not isinstance(value, str):
                        continue
                    label = value.strip()
                    if label and data.setdefault(field, label) != label:
                        raise LsegSchemaError(
                            f"Conflicting {source} values for {product.underlying_ric!r}"
                        )
            enriched.append(Product.model_validate(data))
        return enriched

    def enrich_option_exercise_styles(
        self, hits: Sequence[dict[str, object]]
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
                ).get_data(session=self.session)
                if not response.is_success:
                    logger.warning(
                        f"LSEG exercise-style request failed for {len(batch):,} RICs"
                    )
                    continue
                table = rename_columns(parse_raw_table(response.data.raw), {}, normalize=True)
                for ric, value in zip(
                    table["instrument_code"], table["exercise_style"], strict=True
                ):
                    if (
                        isinstance(ric, str)
                        and (style := parse_exercise_type(value)) is not None
                    ):
                        styles[ric] = style
            except LDError as error:
                logger.warning(
                    f"LSEG exercise-style request failed for {len(batch):,} RICs: {error}"
                )
        return [
            hit | {"ExerciseStyle": styles[ric]}
            if isinstance(ric := hit.get("RIC"), str) and ric in styles
            else hit
            for hit in hits
        ]

    def request_option_contracts(
        self,
        underlyings: str | Sequence[str],
        first_expiry: Date,
        last_expiry: Date | None = None,
        *,
        exact_rics: bool = False,
    ) -> dict[str, list[dict[str, object]]]:
        """
        Discover indexed equity and index option RICs by underlying and expiry.

        Try the consolidated US RIC when Search returns no matches for a listing.
        """

        if last_expiry is not None and last_expiry < first_expiry:
            raise ValueError("Last expiry must be on or after first expiry.")

        fields = "RIC,ExpiryDate,StrikePrice,CallPutOption,ExerciseStyle,Currency,ContractType"
        window_limit = 10_000
        rics = [underlyings] if isinstance(underlyings, str) else underlyings
        names = (
            dict.fromkeys(ric.strip() for ric in rics)
            if exact_rics
            else self.normalize_asset_names(rics)
        )
        results: dict[str, list[dict[str, object]]] = {}
        for underlying in names:
            windows = [(first_expiry, last_expiry)]
            contracts: list[dict[str, object]] = []
            search_ric = None
            while windows:
                lower, upper = windows.pop()
                if search_ric is None:
                    search_ric, total, hits = self._request_initial_option_hits(
                        underlying, lower, fields, top=window_limit, last_expiry=upper
                    )
                else:
                    total, hits = self._request_option_search_hits(
                        search_ric, lower, fields, top=window_limit, last_expiry=upper
                    )
                if total <= window_limit:
                    contracts.extend(hits)
                    continue

                if lower == first_expiry and upper == last_expiry:
                    logger.info(
                        f"{underlying} | {total:,} option quotes exceed the {window_limit:,} "
                        "Search limit, fetching smaller windows"
                    )
                # Bisect on an observed expiry when Search's result window fills.
                if upper == lower or lower == Date.max:
                    contracts.extend(
                        self._request_option_strike_windows(
                            search_ric, lower, fields, window_limit
                        )
                    )
                    continue
                midpoint = parse_date(hits[len(hits) // 2].get("ExpiryDate"))
                if midpoint is None or not (lower <= midpoint.date() <= (upper or Date.max)):
                    raise LsegSchemaError(f"Invalid option expiry in search for {underlying}")
                split = max(midpoint.date(), lower + TimeDelta(days=1))
                windows.extend(((split, upper), (lower, split - TimeDelta(days=1))))
            results[underlying] = contracts
        return results

    def _request_option_strike_windows(
        self, underlying: str, expiry: Date, fields: str, window_limit: int
    ) -> list[dict[str, object]]:
        """
        Recover a crowded expiry through strike windows without splitting a strike's quotes.
        """

        contracts: list[dict[str, object]] = []
        lower = Decimal(0)
        while True:
            total, hits = self._request_option_search_hits(
                underlying,
                expiry,
                fields,
                top=window_limit,
                last_expiry=expiry,
                strike_filter=f"StrikePrice gt {lower:f}",
                order_by="StrikePrice",
            )
            if total <= window_limit:
                contracts.extend(hits)
                return contracts
            try:
                strikes = [Decimal(str(hit["StrikePrice"])) for hit in hits]
            except (InvalidOperation, KeyError) as error:
                raise LsegSchemaError(
                    f"Invalid option strike in search for {underlying}"
                ) from error
            if any(not strike.is_finite() or strike <= lower for strike in strikes):
                raise LsegSchemaError(f"Invalid option strike in search for {underlying}")
            boundary = strikes[-1]
            if any(strike > boundary for strike in strikes):
                raise LsegSchemaError(f"Unordered option strikes in search for {underlying}")
            contracts.extend(
                hit for hit, strike in zip(hits, strikes, strict=True) if strike < boundary
            )
            count, boundary_hits = self._request_option_search_hits(
                underlying,
                expiry,
                fields,
                top=window_limit,
                last_expiry=expiry,
                strike_filter=f"StrikePrice eq {boundary:f}",
            )
            if not 0 < count <= window_limit:
                raise LsegSchemaError(
                    f"Cannot retrieve all option RICs for {underlying} on {expiry} at {boundary}"
                )
            contracts.extend(boundary_hits)
            lower = boundary

    def select_liquid_expiries(
        self,
        underlying: str,
        first_expiry: Date,
        last_expiry: Date,
        *,
        today: Date,
        limit: int = DEFAULT_MAX_MATURITIES,
        excluded: Iterable[Date] = (),
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    ) -> list[Date]:
        """
        Select listed dates by total recent volume, then latest open interest.
        Avoid pricing calls when every eligible expiry fits in the selection.
        """

        if limit < 1 or lookback_days < 1:
            raise ValueError("Limit and lookback days must be positive.")
        if last_expiry < first_expiry:
            raise ValueError("Last expiry must be on or after first expiry.")
        if last_expiry < today:
            return []

        underlying = underlying.strip()
        if not underlying:
            raise ValueError("An underlying RIC is required.")
        first_expiry = max(first_expiry, today)
        hits = self.request_option_contracts(
            underlying, first_expiry, last_expiry, exact_rics=True
        )[underlying]
        ignored = set(excluded)
        expiries: dict[str, Date] = {}
        for hit in hits:
            ric = hit.get("RIC")
            expiry = parse_date(hit.get("ExpiryDate"))
            if not isinstance(ric, str) or not ric.strip() or expiry is None:
                raise LsegSchemaError(f"Missing option RIC or expiry for {underlying}")
            day = expiry.date()
            if day in ignored or not first_expiry <= day <= last_expiry:
                continue
            if expiries.setdefault(ric.strip(), day) != day:
                raise LsegSchemaError(f"Conflicting expiry dates for {ric}")

        dates = set(expiries.values())
        if len(dates) <= limit:
            return sorted(dates)

        start = today - TimeDelta(days=lookback_days)
        end = today - TimeDelta(days=1)
        logger.info(
            f"{underlying} | ranking {len(dates)} expiries across {len(expiries):,} RICs "
            f"for {limit} slots ({start} to {end})"
        )
        return self.rank_expiries_by_activity(expiries, start, end, underlying=underlying)[:limit]

    def rank_expiries_by_activity(
        self, expiries: Mapping[str, Date], start: Date, end: Date, *, underlying: str = ""
    ) -> list[Date]:
        """
        Keep pricing requests separate by expiry so a failed batch cannot taint other dates.
        """

        if end < start:
            raise ValueError("Activity end date must be on or after the start date.")
        by_date: dict[Date, list[str]] = {}
        for ric, day in expiries.items():
            by_date.setdefault(day, []).append(ric)

        scores: dict[Date, tuple[float, float]] = {}
        unobserved: list[Date] = []
        failed = 0
        for day, contracts in by_date.items():
            try:
                score = self.compute_expiry_activity(contracts, start, end)
            except (LDError, httpx.HTTPError, TimeoutError, ValueError) as error:
                failed += 1
                logger.error(
                    f"{underlying} | {day} | skipping expiry after pricing failed "
                    f"({len(contracts)} RICs, e.g. {contracts[0]}) | {error}"
                )
                continue
            except Exception:  # noqa: BLE001 - isolate unexpected SDK failures by expiry
                failed += 1
                logger.exception(f"{underlying} | {day} | unexpected pricing failure, skipping expiry")
                continue
            if score is None:
                unobserved.append(day)
            else:
                scores[day] = score

        if failed or unobserved:
            logger.warning(
                f"{underlying} | {len(scores)} ranked, {failed} failed and excluded, "
                f"{len(unobserved)} without activity data ranked last"
            )

        def rank_expiry(day: Date) -> tuple[float, float, Date]:
            volume, interest = scores[day]
            return -volume, -interest, day

        return sorted(scores, key=rank_expiry) + sorted(unobserved)

    def compute_expiry_activity(
        self, contracts: Sequence[str], start: Date, end: Date
    ) -> tuple[float, float] | None:
        """
        Aggregate a single expiry only after all of its pricing batches succeed.
        """

        volume = interest = 0.0
        observed = False
        for batch in batched(contracts, 20, strict=False):
            payloads = self.request_historical_payloads(
                batch, start, end, ("ACVOL_UNS", "OPINT_1")
            )
            for payload in payloads:
                if payload.ric not in batch:
                    raise LsegSchemaError(f"Unexpected option history for {payload.ric}")
                traded, outstanding = compute_option_activity(payload, start, end)
                if traded is not None or outstanding is not None:
                    observed = True
                    volume += traded or 0
                    interest += outstanding or 0
        return (volume, interest) if observed else None

    def discover_maturity_dates(
        self, underlyings: str | Sequence[str], first_expiry: Date, max_maturities: int
    ) -> dict[str, list[Date]]:
        """
        Discover the nearest distinct option expiry dates for each underlying RIC.
        """

        if max_maturities < 1:
            raise ValueError("Maximum maturities must be positive.")
        rics = [underlyings] if isinstance(underlyings, str) else underlyings
        results: dict[str, list[Date]] = {}
        for ric in dict.fromkeys(name.strip() for name in rics):
            dates: list[Date] = []
            lower = first_expiry
            search_ric = None
            for _ in range(max_maturities):
                if search_ric is None:
                    search_ric, total, hits = self._request_initial_option_hits(
                        ric, lower, "ExpiryDate", top=1
                    )
                else:
                    total, hits = self._request_option_search_hits(
                        search_ric, lower, "ExpiryDate", top=1
                    )
                if not hits:
                    break
                expiry = parse_date(hits[0].get("ExpiryDate"))
                if expiry is None or expiry.date() < lower:
                    raise LsegSchemaError(f"Invalid option expiry in search for {ric}")
                maturity_date = expiry.date()
                dates.append(maturity_date)
                if total == 1 or maturity_date == Date.max:
                    break
                lower = maturity_date + TimeDelta(days=1)
            results[ric] = dates
        return results

    def _request_initial_option_hits(
        self,
        underlying: str,
        first_expiry: Date,
        fields: str,
        *,
        top: int,
        last_expiry: Date | None = None,
    ) -> tuple[str, int, list[dict[str, object]]]:
        total, hits = self._request_option_search_hits(
            underlying, first_expiry, fields, top=top, last_expiry=last_expiry
        )
        if hits:
            return underlying, total, hits

        root, _, suffix = underlying.rpartition(".")
        if not root or suffix not in {"OQ", "N"}:
            return underlying, total, hits

        consolidated_rics = (f"{root}.O",) if suffix == "OQ" else (root, f"{root}.K")
        for ric in consolidated_rics:
            total, hits = self._request_option_search_hits(
                ric, first_expiry, fields, top=top, last_expiry=last_expiry
            )
            if hits:
                return ric, total, hits
        return underlying, total, hits

    def _request_option_search_hits(
        self,
        underlying: str,
        first_expiry: Date,
        fields: str,
        *,
        top: int,
        last_expiry: Date | None = None,
        strike_filter: str | None = None,
        order_by: str = "ExpiryDate",
    ) -> tuple[int, list[dict[str, object]]]:
        escaped_ric = underlying.replace("'", "''")
        filters = (
            f"UnderlyingQuoteRIC eq '{escaped_ric}' and RCSAssetClass eq 'OPT'"
            f" and IsChain eq false and ExpiryDate ge {first_expiry.isoformat()}"
        )
        if last_expiry is not None:
            filters += f" and ExpiryDate le {last_expiry.isoformat()}"
        if strike_filter is not None:
            filters += f" and {strike_filter}"

        # The caller splits capped windows. Keep all other SDK warnings visible.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Search result for .* not full\.\nResult is maxed at 10000 ",
                category=UserWarning,
                module=r"lseg\.data\.content\.search\._data_provider$",
            )
            (payload,) = self.request_search_payloads(
                view=search.Views.EQUITY_DERIVATIVE_QUOTES,
                filter=filters,
                order_by=order_by,
                select=fields,
                top=top,
            )
        if len(payload.hits) != min(payload.total, top):
            raise LsegSchemaError(f"Incomplete option search response for {underlying}")
        return payload.total, payload.hits

    @log_method
    def get_index_components(self, index_ric: str = "0#.SPX") -> list[str]:
        payloads = self.request_reference_payloads(index_ric, "TR.RIC")
        return [
            str(record["Instrument"])
            for payload in payloads
            for record in payload.iter_records()
        ]


def compute_option_activity(
    payload: HistoricalPayload, start: Date, end: Date
) -> tuple[float | None, float | None]:
    """
    Sum daily volume and take the latest valid open interest for one contract.
    """

    volumes: dict[Date, float] = {}
    interests: dict[Date, float] = {}
    for row in payload.iter_records():
        timestamp = parse_date(row.get("DATE"))
        if timestamp is None or not start <= timestamp.date() <= end:
            continue
        for field, values in (("ACVOL_UNS", volumes), ("OPINT_1", interests)):
            raw = row.get(field)
            if isinstance(raw, (int, float, str)):
                try:
                    value = float(raw)
                except ValueError:
                    continue
                if isfinite(value) and value >= 0:
                    values[timestamp.date()] = value
    volume = sum(volumes.values()) if volumes else None
    interest = interests[max(interests)] if interests else None
    return volume, interest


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


def to_snake_case(value: str) -> str:
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def parse_raw_table(raw_data: Mapping[str, Any]) -> dict[str, list[object]]:
    """
    Decode the content API's RDP or UDF headers/data JSON into columns.
    """

    headers = raw_data.get("headers")
    rows = raw_data.get("data")
    if headers is None or rows is None:
        raise LsegSchemaError("LSEG response must contain headers and data")

    if len(headers) == 1 and isinstance(headers[0], list):
        headers = headers[0]

    names = []
    date_columns = []
    for header in headers:
        name = header.get("title") or header.get("displayName") or header.get("name")
        if not isinstance(name, str) or not name:
            raise LsegSchemaError("LSEG headers must identify each column")
        names.append(name)
        identifier = str(header.get("name") or header.get("field") or name).lower()
        if header.get("type") in {"date", "datetime"} or identifier.endswith(".date"):
            date_columns.append(name)

    if len(set(names)) != len(names):
        raise LsegSchemaError("LSEG response contains duplicate column titles")

    table: dict[str, list[object]] = {name: [] for name in names}
    for row in rows:
        if len(row) != len(names):
            raise LsegSchemaError("LSEG data rows must match the header width")
        for name, value in zip(names, row, strict=True):
            table[name].append(parse_date(value) if name in date_columns else value)
    return table


def rename_columns(
    table: Mapping[str, Sequence[object]], names: Mapping[str, str], normalize: bool = False
) -> dict[str, list[object]]:
    """
    Rename columns and optionally normalize their titles, rejecting collisions.
    """

    result = {}
    for name, values in table.items():
        output_name = names.get(name, name)
        if normalize:
            output_name = to_snake_case(output_name)
        if output_name in result:
            raise LsegSchemaError(f"Duplicate output column: {output_name!r}")
        result[output_name] = list(values)
    return result


def parse_date(value: object) -> DateTime | None:
    """
    Parse an LSEG date value and convert aware timestamps to naive UTC.
    """

    if value is None or value == "":
        return None
    if isinstance(value, DateTime):
        parsed = value
    elif isinstance(value, Date):
        parsed = DateTime.combine(value, DateTime.min.time())
    elif isinstance(value, str):
        try:
            parsed = DateTime.fromisoformat(value)
        except ValueError as error:
            raise LsegSchemaError(f"Invalid LSEG date: {value!r}") from error
    else:
        raise LsegSchemaError(f"Invalid LSEG date: {value!r}")
    return parsed.astimezone(UTC).replace(tzinfo=None) if parsed.tzinfo else parsed
