from __future__ import annotations

import os
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from datetime import date as Date
from datetime import datetime as DateTime
from datetime import timedelta as TimeDelta
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from itertools import batched
from typing import Any, Self, cast, overload

import lseg.data as ld
from lseg.data.content import fundamental_and_reference, historical_pricing, search
from lseg.data.content.historical_pricing import Intervals
from lseg.data.errors import EndpointError
from lseg.data.session import Session
lazy import pandas as pd

from exfa.config import normalize_lseg_assets
from exfa.data_model.products import Product
from exfa.provider.adapters import Adapter, PandasAdapter
from exfa.utils import log_method
from exfa.utils.logger import logger

from .content_layer import ContentDefinition, ContentExecutor, ContentResponse
from .errors import LsegSchemaError
from .payload import HistoricalPayload, Payload, ReferencePayload, SearchPayload, iter_payloads


class PriceField(StrEnum):
    CLOSE = "TRDPRC_1"
    HIGH = "HIGH_1"
    LOW = "LOW_1"
    BID = "BID"
    ASK = "ASK"
    VWAP = "VWAP"
    VOLUME = "ACVOL_UNS"
    TURNOVER = "TRNOVR_UNS"


class YieldField(StrEnum):
    YIELD = "YIELD"
    OPEN = "OPEN_YLD"
    HIGH = "HIGH_YLD"
    LOW = "LOW_YLD"


DEFAULT_PRICE_FIELDS: tuple[PriceField, ...] = (
    PriceField.CLOSE,
    PriceField.HIGH,
    PriceField.LOW,
    PriceField.BID,
    PriceField.ASK,
    PriceField.VWAP,
    PriceField.VOLUME,
)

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
    ) -> None: ...

    @overload
    def __init__(
        self,
        config: LsegConfig | None = None,
        *,
        adapter: Adapter[T],
        verbose: bool = False,
        max_concurrency: int = 5,
    ) -> None: ...

    def __init__(
        self,
        config: LsegConfig | None = None,
        adapter: Adapter[T] | None = None,
        verbose: bool = False,
        max_concurrency: int = 5,
    ) -> None:
        self.config = config if config is not None else LsegConfig.from_env()
        self._session: Session | None = None
        self._adapter = adapter if adapter is not None else cast(Adapter[T], PandasAdapter())
        self._executor = ContentExecutor(max_concurrency)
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
        return list(iter_payloads(response.data.raw, payload_type))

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
    def _search_definition() -> ContentDefinition:
        # TODO
        raise NotImplementedError()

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

    def request_search_payloads(self) -> list[SearchPayload]:
        # TODO
        raise NotImplementedError()

    async def request_search_payloads_async(self) -> list[SearchPayload]:
        # TODO
        raise NotImplementedError()

    def request_reference_data(
        self,
        assets: str | Sequence[str],
        fields: str | Sequence[str],
        parameters: str | dict[str, Any] | None = None,
    ) -> dict[str, list[object]]:
        """
        Fetch and parse reference data without applying the output adapter.
        """

        if isinstance(parameters, str):
            key, separator, value = parameters.partition("=")
            if not separator or not key.strip():
                raise ValueError("String parameters must contain a key=value pair")
            parameters = {key.strip(): value.strip()}

        response = fundamental_and_reference.Definition(
            universe=self.normalize_asset_names(assets),
            fields=[fields] if isinstance(fields, str) else list(fields),
            parameters=parameters,
        ).get_data(session=self.session)

        if not response.is_success or response.errors:
            codes = extract_lseg_error_codes(response.errors)
            code = codes.pop() if len(codes) == 1 else None
            error_args = {"code": code} if isinstance(code, int) else {}
            raise EndpointError(
                message=f"LSEG reference request failed: {response.errors}", **error_args
            )

        raw_data = cast(Mapping[str, Any], response.data.raw)
        if error := raw_data.get("error"):
            raise EndpointError(message=f"LSEG reference request failed: {error}")
        return parse_raw_table(raw_data)

    def request_underlying_quotes(
        self, rics: str | Sequence[str]
    ) -> dict[str, list[dict[str, object]]]:
        """
        Fetch LSEG Search records for exact RICs across asset classes.
        """

        names = [rics] if isinstance(rics, str) else rics
        quotes: dict[str, list[dict[str, object]]] = {ric.strip(): [] for ric in names}
        fields = ",".join(("RIC", *UNDERLYING_QUOTE_FIELDS))
        for batch in batched(quotes, 100, strict=False):
            escaped_rics = (ric.replace("'", "''") for ric in batch)
            filter_values = " ".join(f"'{ric}'" for ric in escaped_rics)
            batch_quotes = set(batch)
            response = search.Definition(
                view=search.Views.SEARCH_ALL,
                filter=f"RIC in ({filter_values})",
                select=fields,
                top=10_000,
            ).get_data(session=self.session)
            if not response.is_success or response.errors:
                raise EndpointError(
                    message=f"LSEG underlying search failed: {response.errors}"
                )

            raw = response.data.raw
            if not isinstance(raw, Mapping):
                raise LsegSchemaError("Invalid LSEG underlying search response")
            hits = raw.get("Hits", [])
            if not isinstance(hits, list) or raw.get("Total") != len(hits):
                raise LsegSchemaError("Incomplete LSEG underlying search response")
            for hit in hits:
                ric = hit.get("RIC") if isinstance(hit, dict) else None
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
        response = search.Definition(
            view=search.Views.EQUITY_DERIVATIVE_QUOTES,
            filter=filters,
            order_by=order_by,
            select=fields,
            top=top,
        ).get_data(session=self.session)
        if not response.is_success or response.errors:
            raise EndpointError(
                message=f"LSEG option search failed for {underlying}: {response.errors}"
            )

        raw = response.data.raw
        if not isinstance(raw, Mapping):
            raise LsegSchemaError(f"Invalid option search response for {underlying}")
        total = raw.get("Total")
        hits = raw.get("Hits", [])
        if (
            not isinstance(total, int)
            or not isinstance(hits, list)
            or len(hits) != min(total, top)
            or any(not isinstance(hit, dict) for hit in hits)
        ):
            raise LsegSchemaError(f"Incomplete option search response for {underlying}")
        return total, cast(list[dict[str, object]], hits)

    def request_timeseries_fields(
        self,
        assets: str | Sequence[str],
        fields: str | Sequence[str] | Mapping[str, str],
        start_date: Date,
        end_date: Date,
        frequency: str = "D",
        currency: str | None = None,
    ) -> dict[str, list[object]]:
        """
        Fetch fields independently and outer-join their observation dates.

        Strings and sequences derive output names from field identifiers.
        A mapping supplies explicit field-to-output-column names.
        """

        items: list[tuple[str, str]]
        if isinstance(fields, Mapping):
            items = [(str(field), str(name)) for field, name in fields.items()]
        else:
            requested = [fields] if isinstance(fields, str) else fields
            items = [(field, normalize_field_name(field)) for field in requested]
        if not items:
            raise ValueError("At least one time-series field is required.")

        parameters: dict[str, Any] = {
            "SDate": start_date.isoformat(),
            "EDate": end_date.isoformat(),
            "Frq": frequency,
        }
        if currency is not None:
            parameters["Curn"] = currency
        series = [
            normalize_reference_timeseries(
                self.request_reference_data(assets, [f"{field}.date", field], parameters),
                name,
            )
            for field, name in items
        ]
        return join_timeseries(series)

    @log_method
    def get_trbc(self, assets: str | Sequence[str]) -> T:
        """
        Return static country and TRBC classifications, one row per asset.
        """

        warnings.deprecated("This function has been deprecated")

        table = self.request_reference_data(
            assets,
            [
                "TR.HeadquartersCountry",
                "TR.TRBCEconomicSector",
                "TR.TRBCBusinessSector",
                "TR.TRBCIndustryGroup",
                "TR.TRBCIndustry",
                "TR.TRBCActivity",
            ],
        )
        table = rename_columns(
            table,
            {"Instrument": "asset", "instrument": "asset", "RIC": "asset", "ric": "asset"},
            normalize=True,
        )
        if "asset" not in table:
            raise LsegSchemaError("Reference data must identify the asset")
        positions = sorted(
            range(len(table["asset"])), key=lambda row: str(table["asset"][row])
        )
        return self._adapter.shape_raw_data(
            {name: [values[row] for row in positions] for name, values in table.items()}
        )

    @log_method
    def get_prices(
        self,
        assets: str | Sequence[str],
        start_date: Date,
        end_date: Date,
        fields: str | Sequence[PriceField | str] = DEFAULT_PRICE_FIELDS,
        allow_missing_quotes: bool = False,
    ) -> T:
        """
        Return historical pricing indexed by ``(date, asset)``.
        """

        universe = self.normalize_asset_names(assets)
        requested = list(dict.fromkeys([fields] if isinstance(fields, str) else fields))

        series: list[dict[str, list[object]]] = []
        for field in requested:
            remaining = universe
            while True:
                response = historical_pricing.summaries.Definition(
                    universe=remaining,
                    start=start_date,
                    end=end_date,
                    fields=[field],
                ).get_data(session=self.session)

                if response.is_success and not response.errors:
                    raw_data = cast(dict[str, Any] | list[dict[str, Any]], response.data.raw)
                    series.append(normalize_prices(raw_data, remaining, field))
                    break

                unsupported = set()
                if allow_missing_quotes and field in (PriceField.BID, PriceField.ASK):
                    for error in response.errors or ():
                        if getattr(error, "code", None) != "TSCC.QS.UserRequestError.90006":
                            break
                        match = re.search(
                            r"Requested ric: (\S+)\. Requested fields:",
                            getattr(error, "message", ""),
                        )
                        if match is None or match[1] not in remaining:
                            break
                        unsupported.add(match[1])
                    else:
                        if unsupported:
                            logger.warning(
                                f"LSEG {field} unavailable for {sorted(unsupported)}"
                            )
                            remaining = [ric for ric in remaining if ric not in unsupported]
                            if remaining:
                                continue
                            series.append({"date": [], "asset": [], str(field).lower(): []})
                            break

                raise EndpointError(message=f"LSEG pricing request failed: {response.errors}")

        if not series:
            raise ValueError("At least one price field is required.")
        return self._adapter.shape_raw_data(join_timeseries(series), index=("date", "asset"))

    @log_method
    def get_market_cap(
        self,
        assets: str | Sequence[str],
        start_date: Date,
        end_date: Date,
        currency: str | None = None,
    ) -> T:
        warnings.deprecated("This function has been deprecated")

        table = self.request_timeseries_fields(
            assets, {"TR.CompanyMarketCap": "market_cap"}, start_date, end_date, "D", currency
        )
        return self._adapter.shape_raw_data(table, index=("date", "asset"))

    @log_method
    def get_shares_outstanding(
        self, assets: str | Sequence[str], start_date: Date, end_date: Date
    ) -> T:
        warnings.deprecated("This function has been deprecated")

        table = self.request_timeseries_fields(
            assets, {"TR.SharesOutstanding": "shares_outstanding"}, start_date, end_date
        )
        return self._adapter.shape_raw_data(table, index=("date", "asset"))

    @log_method
    def get_value_fundamentals(
        self,
        assets: str | Sequence[str],
        start_date: Date,
        end_date: Date,
        currency: str | None = None,
    ) -> T:
        warnings.deprecated("This function has been deprecated")

        table = self.request_timeseries_fields(
            assets,
            {
                "TR.CompanyMarketCap": "market_cap",
                "TR.Revenue": "revenue",
                "TR.TotalEquity": "book_value",
                "TR.CashFromOperatingActivities": "operating_cash_flow",
            },
            start_date,
            end_date,
            "D",
            currency,
        )
        return self._adapter.shape_raw_data(table, index=("date", "asset"))

    @log_method
    def get_index_components(self, index_ric: str = "0#.SPX") -> list[str]:
        result = self.request_reference_data(index_ric, "TR.RIC")
        return [str(elem) for elem in result["Instrument"]]


def to_snake_case(value: str) -> str:
    value = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()


def normalize_field_name(field: str) -> str:
    """
    Convert an LSEG field identifier to an output column name.
    """

    return to_snake_case(field.removeprefix("TR."))


def extract_lseg_error_codes(errors: Sequence[object]) -> set[int | None]:
    """
    Read error codes from SDK error records, including partial-response tuples.
    """

    codes: set[int | None] = set()
    for error in errors:
        code = error[0] if isinstance(error, tuple) and error else getattr(error, "code", None)
        codes.add(code if isinstance(code, int) else None)
    return codes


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


def normalize_reference_timeseries(
    table: Mapping[str, Sequence[object]], name: str
) -> dict[str, list[object]]:
    """
    Identify the reference date, asset, and value columns and normalize observations.
    """

    table = rename_columns(table, {}, normalize=True)
    asset = next(
        (column for column in table if column in {"asset", "instrument", "ric"}), None
    )
    dates = [column for column in table if column == "date" or column.endswith("_date")]
    values = [column for column in table if column != asset and column not in dates]
    if asset is None or len(dates) != 1 or len(values) != 1:
        raise LsegSchemaError(f"Cannot identify date, asset and value in {list(table)}")
    if not name or name in {"date", "asset"}:
        raise LsegSchemaError("Time-series value names must not shadow date or asset")
    return normalize_timeseries(
        {"date": table[dates[0]], "asset": table[asset], name: table[values[0]]}
    )


def normalize_prices(
    raw_data: dict[str, Any] | list[dict[str, Any]],
    assets: Sequence[str],
    field: str,
) -> dict[str, list[object]]:
    """
    Combine historical pricing payloads into normalized observations for one field.
    """

    payloads = raw_data if isinstance(raw_data, list) else [raw_data]
    name = next(
        (member.name.lower() for member in PriceField if member.value == field),
        normalize_field_name(field),
    )
    tables = []
    for payload in payloads:
        table = parse_raw_table(payload)
        table = rename_columns(table, {field: name}, normalize=True)
        if name not in table:
            raise LsegSchemaError(f"Pricing response does not contain field {field!r}")
        if "date_time" in table and "date" not in table:
            table["date"] = table.pop("date_time")
        universe = payload.get("universe")
        asset = universe.get("ric") if isinstance(universe, Mapping) else universe
        if not isinstance(asset, str):
            asset = assets[0] if len(assets) == 1 else None
        if "asset" not in table:
            if asset is None:
                raise LsegSchemaError("Pricing response must identify its instrument")
            table["asset"] = [asset] * len(table[name])
        if "date" not in table:
            raise LsegSchemaError("Pricing response must identify its dates")
        tables.append({"date": table["date"], "asset": table["asset"], name: table[name]})

    combined = {
        column: [value for table in tables for value in table[column]]
        for column in ("date", "asset", name)
    }
    return normalize_timeseries(combined)


def normalize_timeseries(table: Mapping[str, Sequence[object]]) -> dict[str, list[object]]:
    """
    Sort observations, remove empty values, and reject conflicting date and asset keys.
    """

    if not {"date", "asset"}.issubset(table):
        raise LsegSchemaError("Historical data must contain date and asset columns")

    value_columns = [column for column in table if column not in {"date", "asset"}]
    observations: dict[tuple[DateTime, str], tuple[object, ...]] = {}
    for row in zip(*table.values(), strict=True):
        record = dict(zip(table, row, strict=True))
        date = parse_date(record["date"])
        asset = record["asset"]
        if date is None or asset is None:
            continue
        if not isinstance(asset, str):
            raise LsegSchemaError("Asset identifiers must be strings")
        values = tuple(record[column] for column in value_columns)
        key = date, asset
        if key in observations and observations[key] != values:
            raise LsegSchemaError("Historical data contains duplicate (date, asset) rows")
        observations[key] = values

    result: dict[str, list[object]] = {
        "date": [],
        "asset": [],
        **{name: [] for name in value_columns},
    }
    for (date, asset), values in sorted(observations.items()):
        if all(value is None for value in values):
            continue
        result["date"].append(date)
        result["asset"].append(asset)
        for name, value in zip(value_columns, values, strict=True):
            result[name].append(value)
    return result


def join_timeseries(
    frames: Sequence[Mapping[str, Sequence[object]]],
) -> dict[str, list[object]]:
    """
    Outer-join normalized series by date and asset, rejecting overlapping value columns.
    """

    columns: list[str] = []
    observations: dict[tuple[object, object], dict[str, object]] = {}
    for frame in frames:
        values = [column for column in frame if column not in {"date", "asset"}]
        if set(values).intersection(columns):
            raise LsegSchemaError("Time-series fields must have distinct output column names")
        columns.extend(values)
        for row in zip(*frame.values(), strict=True):
            record = dict(zip(frame, row, strict=True))
            key = record.pop("date"), record.pop("asset")
            observations.setdefault(key, {}).update(record)
    result: dict[str, list[object]] = {
        "date": [],
        "asset": [],
        **{name: [] for name in columns},
    }
    for (date, asset), record in observations.items():
        result["date"].append(date)
        result["asset"].append(asset)
        for column in columns:
            result[column].append(record.get(column))
    return normalize_timeseries(result)
