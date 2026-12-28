CREATE SCHEMA IF NOT EXISTS dolt;

CREATE TABLE IF NOT EXISTS dolt.forwardprice (
    date DATE NOT NULL,
    act_symbol VARCHAR(10) COLLATE "C" NOT NULL,
    expiration DATE NOT NULL,
    price REAL,
    PRIMARY KEY (date, act_symbol, expiration)
);

CREATE TABLE IF NOT EXISTS dolt.volatility (
    date DATE NOT NULL,
    act_symbol VARCHAR(10) COLLATE "C" NOT NULL,
    expiration DATE NOT NULL,
    strike NUMERIC(7, 2) NOT NULL,
    call_put VARCHAR(4) COLLATE "C" NOT NULL,
    mid REAL,
    bid REAL,
    ask REAL,
    PRIMARY KEY (date, act_symbol, expiration, strike, call_put)
);

CREATE OR REPLACE VIEW dolt.smile AS
SELECT f.date, f.act_symbol, f.expiration, f.price,
       v.strike, v.call_put, v.mid, v.bid, v.ask
FROM dolt.forwardprice AS f
JOIN dolt.volatility AS v USING (date, act_symbol, expiration)
WHERE v.mid > 0.01::REAL AND v.bid > 0.01::REAL AND v.ask > 0.01::REAL
  AND (v.call_put = 'Call' OR v.strike::DOUBLE PRECISION < f.price::DOUBLE PRECISION)
  AND (v.call_put = 'Put' OR v.strike::DOUBLE PRECISION >= f.price::DOUBLE PRECISION);

CREATE OR REPLACE VIEW dolt.ref_data AS
SELECT v.date, i.instrument_id,
       NULL::DOUBLE PRECISION AS open_price,
       NULL::DOUBLE PRECISION AS close_price,
       NULL::DOUBLE PRECISION AS high_price,
       NULL::DOUBLE PRECISION AS low_price,
       NULL::DOUBLE PRECISION AS bid,
       NULL::DOUBLE PRECISION AS ask,
       NULL::DOUBLE PRECISION AS mid_price,
       NULL::DOUBLE PRECISION AS bid_indicative,
       NULL::DOUBLE PRECISION AS ask_indicative,
       NULL::DOUBLE PRECISION AS theo,
       100.0 * v.mid::DOUBLE PRECISION AS implied_volatility,
       100.0 * v.ask::DOUBLE PRECISION AS implied_volatility_ask,
       100.0 * v.bid::DOUBLE PRECISION AS implied_volatility_bid,
       NULL::DOUBLE PRECISION AS delta,
       NULL::DOUBLE PRECISION AS gamma,
       NULL::DOUBLE PRECISION AS vega,
       NULL::DOUBLE PRECISION AS theta,
       NULL::DOUBLE PRECISION AS rho,
       NULL::DOUBLE PRECISION AS volume,
       NULL::BIGINT AS open_interest,
       NULL::DOUBLE PRECISION AS percentage_px_change,
       NULL::DOUBLE PRECISION AS net_absolute_px_change
FROM dolt.volatility v
JOIN catalog.product_symbols s ON s.source = 'dolt' AND s.symbol = v.act_symbol
JOIN catalog.maturities m ON m.product_id = s.product_id AND m.maturity_date = v.expiration
JOIN catalog.instruments i ON i.maturity_id = m.maturity_id AND i.strike = v.strike
    AND v.call_put = CASE i.option_type WHEN 'C' THEN 'Call' WHEN 'P' THEN 'Put' END;

CREATE OR REPLACE VIEW dolt.forward_prices AS
SELECT f.date, m.maturity_id, f.price
FROM dolt.forwardprice f
JOIN catalog.product_symbols s ON s.source = 'dolt' AND s.symbol = f.act_symbol
JOIN catalog.maturities m ON m.product_id = s.product_id AND m.maturity_date = f.expiration;
