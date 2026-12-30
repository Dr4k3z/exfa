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

COMMIT;
