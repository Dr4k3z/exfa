BEGIN;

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

COMMIT;