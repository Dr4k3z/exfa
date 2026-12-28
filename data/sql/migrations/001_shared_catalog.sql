-- Run with psql from the repository root against an existing ExFa database.
\set ON_ERROR_STOP on

BEGIN;

CREATE SCHEMA IF NOT EXISTS catalog;

DO $$
DECLARE
    legacy_tables TEXT[] := ARRAY['products', 'maturities', 'instruments'];
    catalog_tables TEXT[] := legacy_tables || ARRAY['product_symbols'];
    table_name TEXT;
    populated BOOLEAN;
BEGIN
    IF EXISTS (
        SELECT 1 FROM unnest(legacy_tables) AS t(name)
        WHERE to_regclass(format('lseg.%I', t.name)) IS NOT NULL
          AND to_regclass(format('catalog.%I', t.name)) IS NOT NULL
    ) THEN
        IF EXISTS (
            SELECT 1 FROM unnest(legacy_tables) AS t(name)
            WHERE to_regclass(format('lseg.%I', t.name)) IS NULL
        ) THEN
            RAISE EXCEPTION 'The legacy LSEG catalog is incomplete';
        END IF;

        FOREACH table_name IN ARRAY catalog_tables LOOP
            IF to_regclass(format('catalog.%I', table_name)) IS NOT NULL THEN
                EXECUTE format('LOCK TABLE catalog.%I IN ACCESS EXCLUSIVE MODE', table_name);
                EXECUTE format('SELECT EXISTS (SELECT 1 FROM catalog.%I)', table_name)
                    INTO populated;
                IF populated THEN
                    RAISE EXCEPTION 'catalog.% already contains rows. Resolve both catalogs before migrating', table_name;
                END IF;
            END IF;
        END LOOP;

        IF EXISTS (
            SELECT 1 FROM pg_constraint c
            JOIN pg_class source ON source.oid = c.conrelid
            JOIN pg_class target ON target.oid = c.confrelid
            WHERE c.contype = 'f' AND target.relnamespace = 'catalog'::regnamespace
              AND target.relname = ANY(catalog_tables)
              AND (source.relnamespace <> target.relnamespace
                   OR source.relname <> ALL(catalog_tables))
        ) OR EXISTS (
            SELECT 1 FROM pg_depend d
            JOIN pg_rewrite r ON d.classid = 'pg_rewrite'::regclass AND d.objid = r.oid
            JOIN pg_class v ON v.oid = r.ev_class
            JOIN pg_class target ON d.refclassid = 'pg_class'::regclass AND d.refobjid = target.oid
            WHERE target.relnamespace = 'catalog'::regnamespace
              AND target.relname = ANY(catalog_tables)
              AND v.oid <> target.oid
              AND v.oid IS DISTINCT FROM to_regclass('dolt.ref_data')
              AND v.oid IS DISTINCT FROM to_regclass('dolt.forward_prices')
        ) THEN
            RAISE EXCEPTION 'Unexpected objects reference the existing catalog tables';
        END IF;

        CREATE SCHEMA catalog_before_migration;
        FOREACH table_name IN ARRAY catalog_tables LOOP
            IF to_regclass(format('catalog.%I', table_name)) IS NOT NULL THEN
                EXECUTE format('ALTER TABLE catalog.%I SET SCHEMA catalog_before_migration', table_name);
            END IF;
        END LOOP;
        RAISE NOTICE 'Moved the precreated empty catalog tables to catalog_before_migration';
    END IF;

    FOREACH table_name IN ARRAY legacy_tables LOOP
        IF to_regclass(format('lseg.%I', table_name)) IS NOT NULL THEN
            EXECUTE format('ALTER TABLE lseg.%I SET SCHEMA catalog', table_name);
        ELSIF to_regclass(format('catalog.%I', table_name)) IS NULL THEN
            RAISE EXCEPTION 'Missing catalog table %', table_name;
        END IF;
    END LOOP;
END
$$;

ALTER TABLE catalog.products ALTER COLUMN product_id SET DEFAULT gen_random_uuid();
ALTER TABLE catalog.maturities ALTER COLUMN maturity_id SET DEFAULT gen_random_uuid();
ALTER TABLE catalog.instruments ALTER COLUMN instrument_id SET DEFAULT gen_random_uuid(),
    ALTER COLUMN exercise_type DROP NOT NULL;

\i data/sql/catalog_schema.sql

UPDATE catalog.instruments i
SET instrument_name = p.name || ' ' || to_char(m.maturity_date, 'YYYY-MM-DD') || ' ' ||
    trim_scale(i.strike)::text || ' ' || i.option_type
FROM catalog.maturities m JOIN catalog.products p USING (product_id)
WHERE i.maturity_id = m.maturity_id
  AND i.instrument_name IS DISTINCT FROM (
    p.name || ' ' || to_char(m.maturity_date, 'YYYY-MM-DD') || ' ' ||
    trim_scale(i.strike)::text || ' ' || i.option_type
  );

DO $$
DECLARE
    legacy_fk TEXT;
BEGIN
    SELECT conname INTO legacy_fk
    FROM pg_constraint
    WHERE contype = 'f'
      AND conrelid = to_regclass('optionsdx.ref_data')
      AND confrelid = to_regclass('optionsdx.instruments');
    IF legacy_fk IS NULL THEN
        RETURN;
    END IF;

    LOCK TABLE optionsdx.products, optionsdx.maturities, optionsdx.instruments,
        optionsdx.ref_data IN SHARE ROW EXCLUSIVE MODE;

    INSERT INTO catalog.products
        (product_id, name, underlying_ric, asset_type, underlying_currency, market_venue)
    SELECT p.product_id, p.name, p.underlying_ric, p.asset_type, p.underlying_currency, p.market_venue
    FROM optionsdx.products p
    LEFT JOIN catalog.product_symbols s ON s.source = 'optionsdx' AND s.symbol = p.name
    WHERE s.product_id IS NULL
    ON CONFLICT (name) DO NOTHING;

    INSERT INTO catalog.product_symbols (source, symbol, product_id)
    SELECT 'optionsdx', old.name, p.product_id
    FROM optionsdx.products old
    JOIN catalog.products p ON p.name = old.name
    ON CONFLICT (source, symbol) DO NOTHING;

    INSERT INTO catalog.maturities (maturity_id, product_id, maturity_date)
    SELECT DISTINCT ON (s.product_id, m.maturity_date)
        m.maturity_id, s.product_id, m.maturity_date
    FROM optionsdx.maturities m
    JOIN optionsdx.products p USING (product_id)
    JOIN catalog.product_symbols s ON s.source = 'optionsdx' AND s.symbol = p.name
    ORDER BY s.product_id, m.maturity_date, m.maturity_id
    ON CONFLICT (product_id, maturity_date) DO NOTHING;

    INSERT INTO catalog.instruments
        (instrument_id, maturity_id, instrument_name, strike, option_type, exercise_type, currency)
    SELECT DISTINCT ON (m.maturity_id, i.strike, i.option_type)
        i.instrument_id, m.maturity_id,
        p.name || ' ' || to_char(m.maturity_date, 'YYYY-MM-DD') || ' ' ||
            trim_scale(i.strike)::text || ' ' || i.option_type,
        i.strike, i.option_type, i.exercise_type, i.currency
    FROM optionsdx.instruments i
    JOIN optionsdx.maturities om USING (maturity_id)
    JOIN optionsdx.products op USING (product_id)
    JOIN catalog.product_symbols s ON s.source = 'optionsdx' AND s.symbol = op.name
    JOIN catalog.products p ON p.product_id = s.product_id
    JOIN catalog.maturities m ON m.product_id = s.product_id AND m.maturity_date = om.maturity_date
    ORDER BY m.maturity_id, i.strike, i.option_type, i.instrument_id
    ON CONFLICT (maturity_id, strike, option_type) DO NOTHING;

    EXECUTE format('ALTER TABLE optionsdx.ref_data DROP CONSTRAINT %I', legacy_fk);

    WITH canonical_ids AS (
        SELECT oi.instrument_id AS old_id, i.instrument_id AS catalog_id
        FROM optionsdx.instruments oi
        JOIN optionsdx.maturities om USING (maturity_id)
        JOIN optionsdx.products op USING (product_id)
        JOIN catalog.product_symbols s ON s.source = 'optionsdx' AND s.symbol = op.name
        JOIN catalog.maturities m ON m.product_id = s.product_id
            AND m.maturity_date = om.maturity_date
        JOIN catalog.instruments i ON i.maturity_id = m.maturity_id
            AND i.strike = oi.strike AND i.option_type = oi.option_type
    )
    UPDATE optionsdx.ref_data r
    SET instrument_id = canonical_ids.catalog_id
    FROM canonical_ids
    WHERE r.instrument_id = canonical_ids.old_id
      AND canonical_ids.old_id <> canonical_ids.catalog_id;

    ALTER TABLE optionsdx.ref_data ADD CONSTRAINT ref_data_catalog_instrument_fkey
        FOREIGN KEY (instrument_id) REFERENCES catalog.instruments(instrument_id);
END
$$;

\i data/sql/dolt_option_schema.sql

COMMIT;
