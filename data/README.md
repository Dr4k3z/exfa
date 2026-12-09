# LSEG option data

Run the end-of-day download from the repository root with an authenticated
LSEG Data Library session. The job uses ExFa's usual `LSEG_APP_KEY`,
`LSEG_SESSION_NAME`, and `LSEG_CONFIG_NAME` settings. For a desktop session,
open Workspace first.

```sh
uv run data/jobs/get_option_data.py --output data/lseg/options/2026-12-08 \
  --start-date 2026-12-08 --end-date 2026-12-08
```

By default the job requests the previous weekday for Apple, the S&P 500, SAP,
and the EURO STOXX 50. Use `--product apple`, `--product sp500`,
`--product sap`, or `--product euro_stoxx50` to select specific products.
Repeat the argument to select several. Use `--expiry-through YYYY-MM-DD`
to limit discovery to nearer expiries and `--batch-size` to tune how many
option RICs each pricing request includes. The default batch size is 25.

The job writes six Parquet files into a new local directory.

| File | Keys and values |
| --- | --- |
| `products.parquet` | `product_uuid`, underlying RIC, market, asset type, and underlying currency |
| `maturities.parquet` | `maturity_uuid`, `product_uuid`, and expiry date |
| `strikes.parquet` | `strike_uuid`, `maturity_uuid`, and decimal strike |
| `contracts.parquet` | `contract_uuid`, `strike_uuid`, option RIC, call or put, and LSEG currency and contract type when available |
| `underlying_prices.parquet` | Trading date and `product_uuid`, with the underlying close |
| `option_prices.parquet` | Trading date and `contract_uuid`, with option close, bid, ask, settlement, and implied volatility |

UUIDs are stable across runs. Keep each run in a new output directory. When
combining overlapping runs, use the UUIDs and the daily observation keys
above. The underlying close uses `TR.PRICECLOSE`. Option close, bid, and ask
use `TR.CLOSEPRICE`, `TR.BIDPRICE`, and
`TR.ASKPRICE`. Settlement uses `TR.SETTLEMENTPRICE`. The two volatility
columns preserve LSEG's reported values from `TR.IMPLIEDVOLATILITY` and
`TR.EXCHANGEPROVIDEDIMPLIEDVOLATILITY` respectively. Missing values are null.
The job logs failed supplemental field requests.

The date range applies to pricing. Contract discovery uses the LSEG Search
index visible at run time, filtered to expiries on or after the first pricing
date. Coverage of expired or delisted contracts depends on that index and the
account's entitlements. Reconstructing a complete historical chain requires a
historical instrument source such as LSEG Tick History.

The catalog includes contracts that LSEG identifies as calls or puts. The job
reports entries without either side, including complex FLEX combinations.
