BEGIN;

CREATE SCHEMA IF NOT EXISTS lseg;

CREATE TABLE IF NOT EXISTS lseg.vol_surface_fit (
    date DATE NOT NULL,
    product_id UUID NOT NULL REFERENCES catalog.products(product_id),
    model_id TEXT NOT NULL,
    parameter_name TEXT NOT NULL,
    parameter_value DOUBLE PRECISION NOT NULL,

    UNIQUE (date, product_id, model_id, parameter_name)
);

COMMIT;
