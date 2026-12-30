from datetime import date as Date

if bool(__package__):
    from .get_reference_data_async import main, parse_args
else:
    from get_reference_data_async import main, parse_args


if __name__ == "__main__":
    main(parse_args(product="SNDK", start_date=Date(2026, 1, 1), end_date=Date(2026, 12, 23)))
