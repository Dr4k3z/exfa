# Option data

## Import OptionsDX end-of-day data

Apply the [OptionsDX schema](optionsDX_schema.sql) to the same PostgreSQL
database configured for the import job, then pass the extracted files or
quarterly directories. PostgreSQL stores the schema name as lowercase `optionsdx`.

```sh
psql -X -d exfa -v ON_ERROR_STOP=1 -f data/optionsDX_schema.sql
uv run data/jobs/import_optionsdx.py --product NVDA data/optionsDX/nvda_eod_2022q[1-4]-*
```

The job reads comma-delimited `.csv` and `.txt` files recursively. Use
`--currency` and `--exercise-type` to override the USD and American defaults.
Each populated call or put becomes a reference observation in
`optionsdx.ref_data`. The provider's last-trade price maps to `close_price`,
and implied volatility is converted from decimal to percent to match the LSEG
format. Missing implied volatility stays NULL. Reruns upsert observations by
contract and quote date. A validation or database error rolls back the import.
[OptionsDX field definitions](https://www.optionsdx.com/option-chain-field-definitions/)

# LSEG option data

## Refresh the product catalog

With an authenticated LSEG session and the [option schema](option_data_schema.sql)
applied, refresh Apple and Nvidia in PostgreSQL from the repository root.

```sh
uv run data/jobs/get_products.py
```

Set `--rics` to replace the default list, for example
`uv run data/jobs/get_products.py --rics MSFT.O AMZN.O`. The job keeps the full
RIC in `underlying_ric` and uses its root as the product name, such as `AAPL`
for `AAPL.O`. It refreshes the venue, asset category, and currency reported
by LSEG. Repeated runs match the full RIC to preserve existing product UUIDs and
retain stored metadata when a field is missing from a fresh response.

## Refresh the maturity catalog

After applying the option schema and populating `lseg.products`, run:

```sh
uv run data/jobs/set_up/get_maturities.py --year 2027
uv run data/jobs/set_up/get_maturities.py --product AAPL --year 2027
```

The job generates 12 standard US monthly expiry dates per year, accounting
for Good Friday and Juneteenth. It verifies upcoming dates against LSEG Search
and stores expired dates as calendar candidates. Use `--product` to select an
exact stored product name. The default selection is USD products. Reruns
preserve the existing maturity UUIDs.

## Refresh the instrument catalog

Apply the current [option schema](option_data_schema.sql), then run the
instrument job after populating `lseg.maturities`.

```sh
uv run data/jobs/set_up/get_instruments.py
uv run data/jobs/set_up/get_instruments.py --max-strikes 100
uv run data/jobs/set_up/get_instruments.py --product AAPL --maturity-date 2026-12-18
```

Use `--product` with an exact stored product name and `--maturity-date` with
an exact expiry in `YYYY-MM-DD` format. Either filter can be used on its own.

By default the job loads all positive strike levels with a call or put quote
for each selected maturity. When set, `--max-strikes`
takes the lowest distinct strike levels per maturity and includes both sides wherever quoted. The job
stores validated instruments in `lseg.instruments`. The `name` column holds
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
observations in the three weeks leading up to expiry. The strike range is
inclusive and bounds the search. Use the actual OPRA root for the product.
[LSEG archived options guide](https://developers.lseg.com/en/article-catalog/article/finding-expired-options-and-backtesting-a-short-iron-condor-stra)

```sh
uv run data/jobs/set_up/get_maturities.py --product QQQ --year 2022
uv run data/jobs/set_up/get_instruments.py --product QQQ --year 2022 \
  --opra-root QQQ --strike-range 300 380 1
uv run data/jobs/get_reference_data.py --product QQQ --maturity-date 2022-01-21 \
  --start-date 2022-01-10 --end-date 2022-01-21
```

Use an observation window that overlaps the contract's trading life. The
reference-data job requests `THEO_VALUE` and `IMP_VOLT` using the stored archive
RIC. For historical chain membership outside the supplied grid, LSEG offers
Historical Chain Resolution with a Tick History entitlement.
[LSEG Historical Chain Resolution tutorial](https://developers.lseg.com/en/api-catalog/refinitiv-tick-history/refinitiv-tick-history-rth-rest-api/tutorials/rest-api-tutorials/rest-api-tutorial-15--historical-chain-constituents-search)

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

To write to PostgreSQL, apply [the option schema](option_data_schema.sql) in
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
repository and applies the [PostgreSQL schema](dolt_volatilities_schema.sql).
The PostgreSQL role needs permission to create the schema and its objects.

```sh
uv run data/jobs/dolt_transfer_volatilities.py
```

By default, the job transfers the full history in seven-calendar-day chunks.
Set `--start-date` and `--end-date` for an inclusive range, `--chunk-days` to
adjust memory use, or `--dolt-dir` to point to a different local clone.

```sh
uv run data/jobs/dolt_transfer_volatilities.py \
  --start-date 2026-12-01 --end-date 2026-12-07 --chunk-days 1
```

Dolt exports one temporary Parquet file at a time. Polars reads the file and
the job uses PostgreSQL COPY followed by an upsert into
`dolt_volatilities.forwardprice` and `dolt_volatilities.volatility`. Each
chunk commits independently. Rerunning the same range updates changed rows
by their source keys, and existing rows missing from the source are retained.
The `dolt_volatilities.smile` view derives its rows from the imported tables.
