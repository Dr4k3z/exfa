BEGIN;

CREATE SCHEMA IF NOT EXISTS optionsdx;

CREATE TABLE IF NOT EXISTS optionsdx.products (
    product_id UUID PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    underlying_ric TEXT,
    asset_type TEXT,
    underlying_currency TEXT,
    market_venue TEXT,

    CHECK (length(trim(name)) > 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS products_underlying_ric_key ON optionsdx.products (underlying_ric);

CREATE TABLE IF NOT EXISTS optionsdx.maturities (
    maturity_id UUID PRIMARY KEY,
    product_id UUID NOT NULL REFERENCES optionsdx.products(product_id),
    maturity_date DATE NOT NULL,

    UNIQUE (product_id, maturity_date)
);

CREATE TABLE IF NOT EXISTS optionsdx.instruments (
    instrument_id UUID PRIMARY KEY,
    maturity_id UUID NOT NULL REFERENCES optionsdx.maturities(maturity_id),
    instrument_name TEXT NOT NULL,
    strike NUMERIC NOT NULL,
    option_type CHAR(1) NOT NULL,
    exercise_type CHAR(1) NOT NULL,
    currency TEXT,
    lseg_ric TEXT,

    CHECK (strike > 0 AND strike < 'Infinity'::numeric),
    CHECK (option_type IN ('C', 'P')),
    CHECK (exercise_type IN ('E', 'A')),

    UNIQUE (maturity_id, strike, option_type)
);

CREATE TABLE IF NOT EXISTS optionsdx.ref_data (
    date DATE NOT NULL,
    instrument_id UUID NOT NULL
        REFERENCES optionsdx.instruments(instrument_id),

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

COMMIT;
