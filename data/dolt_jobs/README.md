# Refresh Dolt data in PostgreSQL

Run these commands from the repository root after setting up the shared
catalog and PostgreSQL connection. [Database setup](../README.md#set-up-or-migrate-the-shared-catalog)

```sh
dolt -C volatilities pull
uv run data/dolt_jobs/dolt_transfer_volatilities.py --start-date 2026-12-24
```

Replace the example date with the earliest observation date you want to
refresh. The date bounds are inclusive. With only `--start-date`, the job
imports through the latest date in the pulled commit. Omit both date bounds
to reprocess the full history.

The job pins the local Dolt `HEAD` for the whole run. It exports date chunks
to Parquet and upserts new and changed rows into `dolt.forwardprice` and
`dolt.volatility`, reusing catalog IDs for existing products, maturities,
and instruments. Each chunk commits independently. If a run is interrupted,
rerun the same date range.

## Historical corrections and deletions

A pull can revise earlier observation dates. Refresh a range that covers
those dates, or reprocess the full history if the affected dates are unknown.
The current job retains rows in PostgreSQL when they are deleted upstream.

Use `--catalog-only` to register contracts from raw Dolt rows already in
PostgreSQL, for example after adding a source symbol mapping. Use the regular
transfer command after a pull to import the updated observations.

## Check catalog symbol coverage

Run the read-only coverage test against the configured PostgreSQL database.
It counts distinct symbols across both raw Dolt tables and lists those
without a Dolt mapping in `catalog.product_symbols`.

```sh
uv run pytest test/db_covarage_tests/test_unmapped_dolt_symbols.py
```

## Possible improvement for recurring updates

A future checkpoint could record the last successfully imported Dolt commit.
The job could compare it with the new `HEAD`, refresh only the affected dates,
and advance the checkpoint after both Dolt tables finish.
