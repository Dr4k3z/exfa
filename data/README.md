# Option data

## Set up or migrate the shared catalog

The [catalog schema](sql/catalog_schema.sql) owns products, maturities, and
standard option instruments. Product names are unique in the catalog.
Maturities are unique per product and expiry. Instruments are unique per
maturity, decimal strike, and call/put side. Source symbols can be mapped to
an existing product in `catalog.product_symbols`.

For a fresh database, apply the schemas in dependency order.

```sh
psql -X -d exfa -v ON_ERROR_STOP=1 \
  -f data/sql/catalog_schema.sql \
  -f data/sql/lseg_option_schema.sql \
  -f data/sql/optionsDX_option_schema.sql \
  -f data/sql/dolt_option_schema.sql \
  -f data/sql/lseg_equity_schema.sql \
  -f data/sql/lseg_vol_surface_fit_schema.sql
```

For an existing ExFa database, run the
[catalog migration](sql/migrations/001_shared_catalog.sql) before using the updated
jobs or provider. Run it from the repository root. If you already applied
the catalog schema, the migration moves the empty tables to
`catalog_before_migration` in the same transaction. It stops if those
tables contain rows or have unexpected dependencies.

```sh
psql -X -d exfa -v ON_ERROR_STOP=1 -f data/sql/migrations/001_shared_catalog.sql
uv run data/dolt_jobs/dolt_transfer_volatilities.py --catalog-only
```

The migration moves the existing LSEG catalog relations with their UUIDs and
foreign keys, remaps OptionsDX quotes to shared instruments, and retains the
legacy OptionsDX catalog tables for verification. The Dolt backfill runs in
date chunks after the migration and works directly from the raw PostgreSQL
tables. It can be rerun for a subset of dates after resolving source symbols.

The provider's catalog lookups return shared IDs. `get_reference_data` and
`get_vols_grid` accept those IDs with `schema=Schema.LSEG`,
`Schema.OPTIONS_DX`, or `Schema.DOLT`. Use `find_instruments` to look up IDs
by their canonical names.

## Import OptionsDX end-of-day data

Apply the [OptionsDX schema](sql/optionsDX_option_schema.sql) to the database with
the shared catalog, then pass extracted files or directories.

```sh
psql -X -d exfa -v ON_ERROR_STOP=1 -f data/sql/optionsDX_option_schema.sql
uv run data/optionsDX_jobs/import_optionsdx.py data/optionsDX/
uv run data/optionsDX_jobs/import_optionsdx.py --product NVDA data/optionsDX/nvda_eod_2022q[1-4]-*
```

The job reads comma-delimited `.csv` and `.txt` files recursively and infers
tickers from names such as `nvda_eod_202201.txt`. Use `--product` to assign a
set of files to a single catalog product and `--currency` and `--exercise-type`
to override the USD and American defaults. Existing source mappings and exact
catalog names are used first. Pass `--create-products` to admit new tickers.

The job inserts missing expiries and instruments into the shared catalog,
including expired contracts. It keeps existing IDs for matching terms.
Each populated call or put becomes a reference observation in
`optionsdx.ref_data`. The provider's last-trade price maps to `close_price`,
and implied volatility is converted from decimal to percent to match the LSEG
format. Missing implied volatility stays NULL. Reruns upsert observations by
contract and quote date. A validation or database error rolls back the import.
[OptionsDX field definitions](https://www.optionsdx.com/option-chain-field-definitions/)

# LSEG option data

## Refresh the product catalog

With an authenticated LSEG session and the [LSEG option schema](sql/lseg_option_schema.sql)
applied, refresh EURO STOXX 50 constituents in PostgreSQL from the repository root.

```sh
uv run data/lseg_jobs/set_up/get_products.py
```

Use `--index-components` for an explicit constituent chain or `--rics` to
refresh exact quote RICs. Choose one option per run.

```sh
uv run data/lseg_jobs/set_up/get_products.py --index-components '0#.SPX'
uv run data/lseg_jobs/set_up/get_products.py --index-components '0#.STOXX50E'
uv run data/lseg_jobs/set_up/get_products.py --rics .SPX .STOXX50E
```

The last command catalogs the two indices themselves. The job keeps the full
RIC in `underlying_ric` and derives the product name from it, such as `AAPL`
for `AAPL.O` or `.SPX` for the index. It refreshes the venue, asset category, and
currency reported by LSEG. Repeated runs match the full RIC to preserve existing product UUIDs and
retain stored metadata when a field is missing from a fresh response.

## Load equity prices

Apply the [equity schema](sql/lseg_equity_schema.sql) and populate the product
catalog before running the price job.

```sh
uv run data/lseg_jobs/get_equity_prices.py --batch-size 25
uv run data/lseg_jobs/get_equity_prices.py --products BRO ASML --start-date 2026-12-28 --end-date 2026-12-30
```

By default the job requests the last two completed Nasdaq trading days for
catalog products with an underlying RIC. Both dates are inclusive. It requests
one extra day at the start to capture the first session and discards prices
outside the requested interval.

Each batch of 25 products commits independently to `lseg.equity_prices` on
`(date, product_id)`. Within a batch, the job fetches each RIC separately
with up to 8 concurrent requests, 4 request starts per second and 3 retries
for transient errors. Tune these limits with `--max-concurrency`,
`--requests-per-second` and `--max-retries`.

Failed requests leave other products eligible for the same write. Failed
writes are logged with their RICs and later batches continue. Inspect the
final counts for incomplete runs. Rerunning the same date range updates
existing prices and fills gaps without duplicate rows.

## Refresh the maturity catalog

After applying the option schema and populating `catalog.products`, run:

```sh
uv run data/lseg_jobs/set_up/get_maturities.py --year 2027
uv run data/lseg_jobs/set_up/get_maturities.py --product AAPL --year 2027
uv run data/lseg_jobs/set_up/get_maturities.py --product BRO --year 2027 --max-maturities 20 --lookback-days 30
```

The job targets **15 catalog dates per product per year** across all products
with an underlying RIC, including European listings. The year defaults to
the current year. Use `--product` to restrict the run to one exact catalog name.
Existing dates count toward the target and keep their UUIDs. Reruns fill open
slots without replacing earlier selections. Products at or above target are skipped.

For current and future years, the job searches all listed expiries from today
onward in the requested year, including weekly and non-Friday dates. If all
new dates fit, it keeps them all and skips pricing requests. Otherwise it ranks
the candidates using the previous 14 complete calendar days by default.

1. Sum traded volume across days and distinct option RICs for each expiry.
2. Break ties by summing each RIC's latest reported open interest in the window.
3. Prefer earlier dates on ties. Dates with neither measure come last.

The job may finish below target if fewer dates are listed. Rerun as exchanges
list additional expiries. Historical pricing requests cover every candidate
RIC when ranking is needed, which can be expensive for large chains.

The job logs each product before discovery and reports inserted and rejected
rows after the write. It splits oversized Search results into smaller windows.
When a pricing request fails (including permission error `70112`), the job
excludes that expiry from ranking and continues with the remaining dates.
An expiry with a successful but empty response still ranks last. Each product
commits independently. Rejected rows leave valid inserts intact. The final
summary counts product failures separately from per-expiry pricing errors,
which appear in the individual product logs.

For a fully past year, LSEG Search cannot supply expired listings. The job
retains the unverified US monthly calendar fallback for USD products only.
These dates have no liquidity ranking. It skips other currencies for past years.

## Refresh the instrument catalog

Apply the current [LSEG option schema](sql/lseg_option_schema.sql), then run the
instrument job after populating `catalog.maturities`.

```sh
uv run data/lseg_jobs/set_up/get_instruments.py
uv run data/lseg_jobs/set_up/get_instruments.py --max-strikes 100
uv run data/lseg_jobs/set_up/get_instruments.py --product AAPL --year 2027
uv run data/lseg_jobs/set_up/get_instruments.py --product AAPL --maturity-date 2026-12-18
```

Use `--product` with an exact stored product name. Use `--year` to select
all catalog expiries in that year, or `--maturity-date` to select an
exact expiry in `YYYY-MM-DD` format. The job defaults to the current year when neither
expiry filter is supplied.

The job selects maturities with no instruments or at least one null or blank
option RIC. It skips fully mapped maturities and preserves mapped contracts
on partial reruns. For listed options it searches all positive strikes.
When set, `--max-strikes` limits new mappings to the lowest distinct eligible
strike levels per maturity and includes both sides wherever quoted. The job
stores validated instruments in `catalog.instruments`. The `instrument_name` column holds
the computed contract name, such as `AAPL 2026-12-18 250 C`. The job
also stores the exercise type (`A` or `E`), currency when available, and the
exact `lseg_ric` from the selected LSEG listing. The job prefers standard listings.
Apply the current schema to add `lseg_ric` to an existing catalog, then rerun the
instrument job with the desired filters to fill missing RICs on matching rows.
The job skips quotes for which LSEG cannot supply a supported exercise type.
[LSEG listed-option contract reference](https://developers.lseg.com/en/api-catalog/refinitiv-data-platform/refinitiv-data-platform-apis/documentation/manuals-and-guides/ipa-financial-contracts/ipa-financial-contracts-option-contracts-eti)

## Backfill expired US equity and ETF options

LSEG Search drops expired options. For standard US equity and ETF contracts,
the instrument job can build archived OPRA RIC candidates and check them against
daily data from LSEG Historical Pricing. It stores contracts that return
observations in the three weeks leading up to expiry. Use the actual OPRA
root for the product. Without a strike range, the job tries only the missing
strike and call/put combinations already cataloged for each expiry.
Unconfirmed contracts remain eligible for a later run.

```sh
uv run data/lseg_jobs/set_up/get_instruments.py --product BRO --year 2025 --opra-root BRO
uv run data/lseg_jobs/set_up/get_instruments.py --product BRO --year 2026 --opra-root BRO
```

For an empty maturity or to search beyond existing strikes on a partial
maturity, supply an inclusive `--strike-range FIRST LAST STEP`. This replaces
the catalog candidates with both sides of the grid, skipping mapped contracts.
[LSEG archived options guide](https://developers.lseg.com/en/article-catalog/article/finding-expired-options-and-backtesting-a-short-iron-condor-stra)

```sh
uv run data/lseg_jobs/set_up/get_maturities.py --product QQQ --year 2022
uv run data/lseg_jobs/set_up/get_instruments.py --product QQQ --year 2022 \
  --opra-root QQQ --strike-range 300 380 1
uv run data/lseg_jobs/get_reference_data.py --product QQQ --maturity-date 2022-01-21 \
  --start-date 2022-01-10 --end-date 2022-01-21
```

Use an observation window that overlaps the contract's trading life. The
reference-data job requests `THEO_VALUE` and `IMP_VOLT` using the stored archive
RIC. For historical chain membership outside the supplied grid, LSEG offers
Historical Chain Resolution with a Tick History entitlement.
[LSEG Historical Chain Resolution tutorial](https://developers.lseg.com/en/api-catalog/refinitiv-tick-history/refinitiv-tick-history-rth-rest-api/tutorials/rest-api-tutorials/rest-api-tutorial-15--historical-chain-constituents-search)

## Load option reference data

Apply [the LSEG schema](sql/lseg_option_schema.sql) on PostgreSQL 14 or newer
before running either entry point. The async job defaults to all USD products
and the two most recent completed NASDAQ sessions.

```sh
uv run data/lseg_jobs/get_reference_data_async.py --product AAPL --start-date 2026-12-21 --end-date 2026-12-22
```

Both scripts use one pipeline. Filter by `--maturity-date` or `--rics` to
limit the catalog selection. The defaults allow eight concurrent requests,
four starts per second and three retries for transient errors. Tune these
with `--max-concurrency`, `--requests-per-second` and `--max-retries`.
Persistent throttling stops the job after completed work drains.
`--write-batch-size` (also `--batch-size`) now targets observations per
flush, defaulting to 10,000. The writer also flushes every five seconds.

The first run fetches the requested range through each contract's expiry,
including dates loaded before coverage tracking. Subsequent runs skip
completed intervals recorded in `lseg.ref_data_coverage`, including successful
empty responses and days without implied volatility. Today's date remains
open. Rerun to resume partial ingestion. Use `--refresh` to recheck covered
dates for corrections, including when retrying a failed refresh.

## Inspect LSEG reference data coverage

Reapply `psql -X -d exfa -v ON_ERROR_STOP=1 -f data/sql/lseg_option_schema.sql`
to install the coverage views on an existing shared catalog.

```sql
SELECT product_name, catalog_maturities, stored_maturities, missing_maturities,
       maturities_without_instruments, maturities_without_rics, maturities_without_ref_data
FROM lseg.ref_data_product_coverage
WHERE missing_maturities > 0 OR catalog_maturities = 0
ORDER BY missing_maturities DESC, product_name;

SELECT maturity_date, min_date, max_date, date_count,
       longest_consecutive_days, longest_consecutive_weekdays,
       without_instruments, without_rics, without_ref_data
FROM lseg.ref_data_maturity_coverage
WHERE product_name = 'AAPL'
ORDER BY maturity_date;
```

```python
from exfa import PostgresProvider

with PostgresProvider() as provider:
    products = provider.get_lseg_ref_data_coverage(summary=True)
    maturities = provider.get_lseg_ref_data_coverage("AAPL")
    missing = maturities[maturities["date_count"] == 0]
```

Pass one exact catalog name, a list of names, or omit the filter for all products.
A maturity is stored if any contract has a row in `lseg.ref_data`. Each date
counts once across strikes and option sides. Empty maturities have null bounds
and zero counts. The weekday streak skips weekends and breaks on missing
weekdays, including exchange holidays. Coverage cannot identify expiries absent
from the catalog or guarantee that every contract has observations.

Each missing maturity contributes to exactly one count. The detail view exposes
the corresponding boolean flag without the `maturities_` prefix.

| Summary column | Meaning |
| --- | --- |
| `maturities_without_instruments` | No catalog instruments |
| `maturities_without_rics` | Instruments exist but all LSEG RICs are null or blank |
| `maturities_without_ref_data` | At least one usable RIC but no observations |

Query `lseg.ref_data_maturity_status` directly for the flags and IDs without
computing date streaks. A successful empty fetch can still leave a maturity
without observations.

## Load daily option prices

```sh
uv run data/jobs/get_option_prices.py
uv run data/jobs/get_option_prices.py --start-date 2026-12-01 --end-date 2026-12-08
uv run data/jobs/get_option_prices.py --product AAPL --maturity-date 2026-12-18 --start-date 2026-12-08
```

Use `--product` with an exact stored product name and `--maturity-date` with
an exact expiry. The filters can be used independently. By default the job
prices stored instruments for all stored products, with expiries on or after
the first pricing date. The default pricing date is the previous weekday.

The job requests daily closes from LSEG Historical Pricing (`TRDPRC_1`) using
the stored RIC. For older rows missing a RIC it looks up candidates with
matching contract terms and reports any rows it could not resolve. It writes
finite positive closes to `lseg.ref_prices.ref_price`, keyed by date and the
existing instrument ID.

Use `--batch-size` to change how many contracts are processed before each
PostgreSQL commit. The default is 25. Unavailable RICs are reported separately
from request failures. Successful batches remain saved if a later request
fails, and reruns retain stored values where fresh closes are missing.

## Download option data

Run the end-of-day download from the repository root with an authenticated
LSEG Data Library session. The job uses ExFa's usual `LSEG_APP_KEY`,
`LSEG_SESSION_NAME`, and `LSEG_CONFIG_NAME` settings. For a desktop session,
open Workspace first.

```sh
uv run data/jobs/get_option_data.py --output data/lseg/options/2026-12-08 \
  --start-date 2026-12-08 --end-date 2026-12-08
```

To write to PostgreSQL, apply the [LSEG option schema](sql/lseg_option_schema.sql) in
the target database and select `--postgres` in place of `--output`. The schema
can also be applied to a database with the existing product, maturity, and
instrument tables. The job uses the usual `POSTGRES_DATABASE`, `POSTGRES_USER`,
and `POSTGRES_PASSWORD` settings.

```sh
uv run data/jobs/get_option_data.py --postgres --start-date 2026-12-08 --end-date 2026-12-08
```

By default the job requests the previous weekday for Apple, the S&P 500, SAP,
and the EURO STOXX 50. Use `--product apple`, `--product sp500`,
`--product sap`, or `--product euro_stoxx50` to select specific products.
Repeat the argument to select several. Use `--expiry-through YYYY-MM-DD`
to limit discovery to nearer expiries and `--batch-size` to tune how many
option RICs each pricing request includes. The default batch size is 25.

The Parquet destination publishes six files together in a new directory.
The PostgreSQL destination writes products, maturities, instruments, and
option closes in one transaction. Repeating a download keeps catalog IDs and
updates closes for instruments with matching LSEG RICs.

| Parquet file | PostgreSQL table | Keys and values |
| --- | --- | --- |
| `products.parquet` | `products` | `product_id`, product name (the RIC root), full underlying RIC, and underlying market, asset type, and currency |
| `maturities.parquet` | `maturities` | `maturity_id`, `product_id`, and `maturity_date` |
| `instruments.parquet` | `instruments` | `instrument_id`, `maturity_id`, computed contract name, decimal strike, option type, exercise type, and currency |
| `contracts.parquet` | | Per-RIC quote metadata in Parquet |
| `underlying_prices.parquet` | | Trading date and `product_id`, with the underlying close in Parquet |
| `option_prices.parquet` | `ref_prices` | PostgreSQL stores the close by date and instrument ID. Parquet stores per-RIC closes and supplemental fields. |

An instrument can have multiple LSEG RICs, each with its own quote series.
Parquet UUIDs are stable across runs with the same product names. Older
exports used the full RIC as the name and can have different catalog UUIDs.
When combining Parquet runs, use the
catalog and observation keys above. Earlier exports with `strikes.parquet`
use a different contract layout.

The underlying close uses `TR.PRICECLOSE`. Option close, bid, and ask
use `TR.CLOSEPRICE`, `TR.BIDPRICE`, and
`TR.ASKPRICE`. Settlement uses `TR.SETTLEMENTPRICE`. The two volatility
columns preserve LSEG's reported values from `TR.IMPLIEDVOLATILITY` and
`TR.EXCHANGEPROVIDEDIMPLIEDVOLATILITY` respectively. The job reports batch
progress and retries LSEG error 416 with smaller groups of contracts. Missing
fields are null on days with an observation. Contracts with no observations
remain in the catalog. The job logs failed supplemental field requests.

The date range applies to pricing. Contract discovery uses the LSEG Search
index visible at run time, filtered to expiries on or after the first pricing
date. Coverage of expired or delisted contracts depends on that index and the
account's entitlements. Reconstructing a complete historical chain requires a
historical instrument source such as LSEG Tick History.

The catalog includes calls and puts with positive strikes. The job reports
zero strikes and entries without a call or put side, including complex FLEX
combinations.

## Import the Dolt volatilities dataset

Run the transfer with the Dolt CLI on your PATH and set `POSTGRES_DATABASE`,
`POSTGRES_USER`, and `POSTGRES_PASSWORD` in the environment or project-root
`.env`. The job reads the committed HEAD of the local `volatilities/`
repository and applies the [Dolt schema](sql/dolt_option_schema.sql)
after the shared catalog is available.
The PostgreSQL role needs permission to create the schema and its objects.

```sh
uv run data/dolt_jobs/dolt_transfer_volatilities.py
```

By default, the job transfers the full history in seven-calendar-day chunks.
Set `--start-date` and `--end-date` for an inclusive range, `--chunk-days` to
adjust memory use, or `--dolt-dir` to point to a different local clone.

```sh
uv run data/dolt_jobs/dolt_transfer_volatilities.py \
  --start-date 2026-12-01 --end-date 2026-12-07 --chunk-days 1
```

Dolt exports one temporary Parquet file at a time. Polars reads the file and
the job uses PostgreSQL COPY followed by an upsert into
`dolt.forwardprice` and `dolt.volatility`. Each
chunk commits independently. Rerunning the same range updates changed rows
by their source keys, and existing rows missing from the source are retained.
The normalized `dolt.ref_data` and `dolt.forward_prices` views expose catalog
instrument and maturity IDs, respectively. `dolt.ref_data` returns the implied
volatilities in percent. `dolt.smile` retains the source layout and units.

Dolt imports register exact symbol matches automatically. For a symbol that
differs from the canonical name, insert its approved mapping before rerunning
the relevant chunks. For example, after verifying the product identity:

```sql
INSERT INTO catalog.product_symbols (source, symbol, product_id)
SELECT 'dolt', 'BRK.B', product_id FROM catalog.products WHERE name = 'BRKb';
```

Each catalog product can have one Dolt symbol so its canonical observations
have a unique instrument and date. Unmapped quotes remain available in the
raw tables. Use `--create-products` to register unmapped symbols as separate
catalog products after reviewing the aliases.
