if bool(__package__):
    from .get_reference_data_async import main, parse_args
else:
    from get_reference_data_async import main, parse_args


if __name__ == "__main__":
    main(parse_args(require_product=True))
