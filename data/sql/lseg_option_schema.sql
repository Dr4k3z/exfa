BEGIN;

CREATE SCHEMA IF NOT EXISTS lseg;

CREATE TABLE IF NOT EXISTS lseg.ref_data (
    date DATE NOT NULL,
    instrument_id UUID NOT NULL
        REFERENCES catalog.instruments(instrument_id),

    -- Market Prices
    open_price DOUBLE PRECISION,
    close_price DOUBLE PRECISION,
    high_price DOUBLE PRECISION,
    low_price DOUBLE PRECISION,
    bid DOUBLE PRECISION,
    ask DOUBLE PRECISION,
    mid_price DOUBLE PRECISION,
    bid_indicative DOUBLE PRECISION,
    ask_indicative DOUBLE PRECISION,
    theo DOUBLE PRECISION,

    -- Volatilities
    implied_volatility DOUBLE PRECISION,
    implied_volatility_ask DOUBLE PRECISION,
    implied_volatility_bid DOUBLE PRECISION,

    -- Greeks
    delta DOUBLE PRECISION,
    gamma DOUBLE PRECISION,
    vega DOUBLE PRECISION,
    theta DOUBLE PRECISION,
    rho DOUBLE PRECISION,

    -- Trading Activity
    volume DOUBLE PRECISION,
    open_interest BIGINT,
    percentage_px_change DOUBLE PRECISION,
    net_absolute_px_change DOUBLE PRECISION,

    PRIMARY KEY (instrument_id, date)
);

CREATE TABLE IF NOT EXISTS lseg.ref_data_coverage (
    instrument_id UUID REFERENCES catalog.instruments(instrument_id) ON DELETE CASCADE,
    lseg_ric TEXT NOT NULL,
    periods DATEMULTIRANGE NOT NULL,
    PRIMARY KEY (instrument_id, lseg_ric)
);

-- The summary only needs one observation per maturity, regardless of history size.
CREATE OR REPLACE VIEW lseg.ref_data_maturity_status AS
SELECT m.product_id, m.maturity_id, m.maturity_date,
       observed.present IS TRUE AS stored,
       observed.present IS NULL AND contracts.has_ric IS NULL AS without_instruments,
       contracts.has_ric IS FALSE AS without_rics,
       contracts.has_ric IS TRUE AS without_ref_data
FROM catalog.maturities AS m
LEFT JOIN LATERAL (
    SELECT TRUE AS present
    FROM catalog.instruments AS i
    JOIN lseg.ref_data AS r USING (instrument_id)
    WHERE i.maturity_id = m.maturity_id
    LIMIT 1
) AS observed ON TRUE
CROSS JOIN LATERAL (
    -- BOOL_OR is NULL for no contracts and FALSE for contracts with no usable RIC.
    SELECT BOOL_OR(NULLIF(BTRIM(i.lseg_ric), '') IS NOT NULL) AS has_ric
    FROM catalog.instruments AS i
    WHERE observed.present IS NULL AND i.maturity_id = m.maturity_id
) AS contracts;

CREATE OR REPLACE VIEW lseg.ref_data_product_coverage AS
SELECT p.product_id, p.name AS product_name,
       COUNT(m.maturity_id) AS catalog_maturities,
       COUNT(*) FILTER (WHERE m.stored) AS stored_maturities,
       COUNT(*) FILTER (WHERE NOT m.stored) AS missing_maturities,
       COUNT(*) FILTER (WHERE m.without_instruments) AS maturities_without_instruments,
       COUNT(*) FILTER (WHERE m.without_rics) AS maturities_without_rics,
       COUNT(*) FILTER (WHERE m.without_ref_data) AS maturities_without_ref_data
FROM catalog.products AS p
LEFT JOIN lseg.ref_data_maturity_status AS m USING (product_id)
GROUP BY p.product_id;

CREATE OR REPLACE VIEW lseg.ref_data_maturity_coverage AS
SELECT p.product_id, p.name AS product_name, m.maturity_id, m.maturity_date,
       coverage.*, m.without_instruments, m.without_rics, m.without_ref_data
FROM catalog.products AS p
JOIN lseg.ref_data_maturity_status AS m USING (product_id)
CROSS JOIN LATERAL (
    WITH dates AS (
        SELECT DISTINCT r.date
        FROM catalog.instruments AS i
        JOIN lseg.ref_data AS r USING (instrument_id)
        WHERE i.maturity_id = m.maturity_id
    ), numbered AS (
        -- Subtracting the row number gives consecutive dates the same run key.
        -- For weekdays, count five days per week from a Monday epoch.
        SELECT date,
               date - ROW_NUMBER() OVER (ORDER BY date)::int AS calendar_run,
               CASE WHEN EXTRACT(ISODOW FROM date) <= 5 THEN
                   (date_trunc('week', date::timestamp)::date - DATE '2000-01-03') / 7 * 5
                   + EXTRACT(ISODOW FROM date)::int
                   - COUNT(*) FILTER (WHERE EXTRACT(ISODOW FROM date) <= 5)
                       OVER (ORDER BY date)
               END AS weekday_run
        FROM dates
    ), runs AS (
        SELECT date,
               COUNT(*) OVER (PARTITION BY calendar_run) AS calendar_length,
               COUNT(weekday_run) OVER (PARTITION BY weekday_run) AS weekday_length
        FROM numbered
    )
    SELECT MIN(date) AS min_date, MAX(date) AS max_date, COUNT(*) AS date_count,
           COALESCE(MAX(calendar_length), 0) AS longest_consecutive_days,
           COALESCE(MAX(weekday_length), 0) AS longest_consecutive_weekdays
    FROM runs
) AS coverage;

COMMIT;
