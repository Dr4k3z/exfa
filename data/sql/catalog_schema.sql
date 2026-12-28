CREATE SCHEMA IF NOT EXISTS catalog;

CREATE TABLE IF NOT EXISTS catalog.products (
    product_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL UNIQUE,
    underlying_ric TEXT,
    asset_type TEXT,
    underlying_currency TEXT,
    market_venue TEXT,

    CHECK (length(trim(name)) > 0)
);

CREATE UNIQUE INDEX IF NOT EXISTS products_underlying_ric_key
    ON catalog.products (underlying_ric);

CREATE TABLE IF NOT EXISTS catalog.product_symbols (
    source TEXT NOT NULL,
    symbol TEXT COLLATE "C" NOT NULL,
    product_id UUID NOT NULL REFERENCES catalog.products(product_id),
    PRIMARY KEY (source, symbol),

    CHECK (length(trim(symbol)) > 0)
);

-- Dolt observation keys contain the source symbol. Keep one Dolt symbol per
-- product so its canonical views still have one observation per date and key.
CREATE UNIQUE INDEX IF NOT EXISTS product_symbols_dolt_product_key
    ON catalog.product_symbols (product_id) WHERE source = 'dolt';

CREATE TABLE IF NOT EXISTS catalog.maturities (
    maturity_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    product_id UUID NOT NULL REFERENCES catalog.products(product_id),
    maturity_date DATE NOT NULL,

    UNIQUE (product_id, maturity_date)
);

CREATE TABLE IF NOT EXISTS catalog.instruments (
    instrument_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    maturity_id UUID NOT NULL REFERENCES catalog.maturities(maturity_id),
    instrument_name TEXT NOT NULL,
    strike NUMERIC NOT NULL,
    option_type CHAR(1) NOT NULL,
    exercise_type CHAR(1),
    currency TEXT,
    lseg_ric TEXT,

    CHECK (strike > 0 AND strike < 'Infinity'::numeric),
    CHECK (option_type IN ('C', 'P')),
    CHECK (exercise_type IN ('E', 'A')),
    UNIQUE (maturity_id, strike, option_type)
);

CREATE INDEX IF NOT EXISTS instruments_instrument_name_idx
    ON catalog.instruments (instrument_name, instrument_id);
