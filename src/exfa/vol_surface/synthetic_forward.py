import warnings
from datetime import date as Date

import polars as pl
from psycopg import sql

from exfa.config import tables_registry
from exfa.config.enums import Schema
from exfa.provider import PostgresProvider


def get_synthetic_forward_position(
    provider: PostgresProvider[pl.DataFrame],
    start_date: Date,
    end_date: Date,
    product_name: str,
    schema: Schema = Schema.LSEG,
) -> pl.DataFrame:
    if start_date > end_date:
        raise ValueError("start_date must precede end_date.")

    if product_name not in (".SPX", "0#.STOXX50E"):
        warnings.warn(
            "Put-call parity holds exactly only for European options.",
            stacklevel=2,
        )

    table_dict = {
        Schema.LSEG: tables_registry.LSEG_OptionReferenceData_Table.identifier,
        Schema.OPTIONS_DX: tables_registry.OptionsDX_ReferenceData_Table.identifier,
        Schema.DOLT: tables_registry.Dolt_ReferenceData_View.identifier,
    }

    if schema not in table_dict:
        raise ValueError(f"Unsupported option reference data schema: {schema}")

    query = sql.SQL("""
        SELECT
            rd.date,
            rd.instrument_id,
            m.maturity_date,
            i.strike,
            i.option_type,
            rd.bid,
            rd.ask
        FROM {} AS rd
        JOIN catalog.instruments AS i
            ON rd.instrument_id = i.instrument_id
        JOIN catalog.maturities AS m
            ON i.maturity_id = m.maturity_id
        JOIN catalog.products AS p
            ON m.product_id = p.product_id
        WHERE p.name = %(product_name)s
          AND rd.date BETWEEN %(start_date)s AND %(end_date)s
        ORDER BY rd.date, m.maturity_date, i.strike, i.option_type
    """).format(table_dict[schema])

    params = {
        "product_name": product_name,
        "start_date": start_date,
        "end_date": end_date,
    }

    return provider.read_query(query, params)


def compute_synthetic_forward_price(df: pl.DataFrame) -> pl.DataFrame:
    synthetic_forwards = (
        df.select(
            "date",
            "maturity_date",
            "strike",
            "option_type",
            "bid",
            "ask",
        )
        .with_columns(pl.col("strike", "bid", "ask").cast(pl.Float64))
        .filter(
            pl.col("bid").is_finite(),
            pl.col("ask").is_finite(),
            pl.col("strike").is_finite(),
            pl.col("bid") > 0,
            pl.col("ask") >= pl.col("bid"),
            pl.col("maturity_date") > pl.col("date"),
            (pl.col("bid") + pl.col("ask")) / 2 >= 0.1,
            (pl.col("ask") - pl.col("bid")) / pl.col("ask") <= 0.6,
        )
        .pivot(
            on="option_type",
            index=["date", "maturity_date", "strike"],
            values=["bid", "ask"],
        )
        .drop_nulls()
        .with_columns(
            synthetic_bid=pl.col("bid_C") - pl.col("ask_P"),
            synthetic_ask=pl.col("ask_C") - pl.col("bid_P"),
        )
        .with_columns(synthetic_mid=(pl.col("synthetic_bid") + pl.col("synthetic_ask")) / 2)
    )

    forwards = (
        synthetic_forwards.group_by("date", "maturity_date")
        .agg(
            n_strikes=pl.len(),
            mean_strike=pl.col("strike").mean(),
            mean_synthetic=pl.col("synthetic_mid").mean(),
            discount_factor=(-pl.cov("strike", "synthetic_mid") / pl.col("strike").var()),
            r_squared=pl.corr("strike", "synthetic_mid").pow(2),
        )
        .filter(
            pl.col("n_strikes") >= 3,
            pl.col("discount_factor").is_finite(),
            pl.col("discount_factor") > 0,
        )
        .with_columns(
            ttm=(pl.col("maturity_date") - pl.col("date")).dt.total_days() / 365.0,
            forward_price=(
                pl.col("mean_strike") + pl.col("mean_synthetic") / pl.col("discount_factor")
            ),
        )
        .with_columns(implied_rate=-pl.col("discount_factor").log() / pl.col("ttm"))
        .drop("mean_strike", "mean_synthetic")
        .sort("date", "maturity_date")
    )

    return forwards
