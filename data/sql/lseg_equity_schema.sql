BEGIN;

CREATE SCHEMA IF NOT EXISTS lseg;

CREATE TABLE IF NOT EXISTS lseg.equity_trbc (
    product_id UUID PRIMARY KEY REFERENCES catalog.products(product_id),
    country_of_headquarters TEXT,
    trbc_economic_sector_name TEXT,
    trbc_business_sector_name TEXT,
    trbc_industry_group_name TEXT,
    trbc_industry_name TEXT
);

CREATE TABLE IF NOT EXISTS lseg.equity_fundamentals (
    date DATE NOT NULL,
    product_id UUID NOT NULL REFERENCES catalog.products(product_id),

    revenue DOUBLE PRECISION,
    market_cap DOUBLE PRECISION,
    shares_outstanding BIGINT,
    book_value DOUBLE PRECISION,
    operating_cash_flow DOUBLE PRECISION,

    PRIMARY KEY (product_id, date)
);

CREATE TABLE IF NOT EXISTS lseg.equity_prices (
    date date,
    product_id UUID REFERENCES catalog.products(product_id),
    close double precision,
    high double precision,
    low double precision,
    bid double precision,
    ask double precision,
    vwap double precision,
    volume double precision,
    PRIMARY KEY (date, product_id)
);

COMMIT;
