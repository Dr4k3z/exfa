from __future__ import annotations

from datetime import date as Date
from datetime import datetime as DateTime
from datetime import timedelta as TimeDelta

from dateutil.easter import easter
lazy import pandas_market_calendars as mcal

from exfa.config.enums import TradingCalendar


def compute_year_bounds(year: int) -> tuple[Date, Date]:
    """
    Return the first and last dates of a calendar year, inclusive.
    """

    return Date(year, 1, 1), Date(year, 12, 31)


def compute_us_monthly_expiry(year: int, month: int) -> Date:
    """
    Compute the standard US monthly option expiry, adjusted for exchange holidays.
    """

    first = Date(year, month, 1)
    third_friday = first + TimeDelta(days=(4 - first.weekday()) % 7 + 14)
    good_friday = third_friday == easter(year) - TimeDelta(days=2)
    juneteenth = year >= 2022 and month == 6 and third_friday.day in (18, 19)
    return third_friday - TimeDelta(days=1) if good_friday or juneteenth else third_friday


def get_last_business_date() -> Date:
    last_business_day = Date.today() - TimeDelta(days=1)
    while last_business_day.weekday() >= 5:
        last_business_day -= TimeDelta(days=1)
    return last_business_day


def get_last_trading_day(
    cal: str | mcal.MarketCalendar = TradingCalendar.EUREX, n_last: int = 1
) -> Date:
    market = mcal.get_calendar(cal) if isinstance(cal, str) else cal
    yesterday = DateTime.now(market.tz).date() - TimeDelta(days=1)

    lookback = max(365, 2 * n_last)

    while True:
        sessions = get_trading_days(
            yesterday - TimeDelta(days=lookback),
            yesterday,
            market,
        )
        if len(sessions) >= n_last:
            return sessions[-n_last]

        lookback *= 2


def get_business_days(start_date: Date, end_date: Date) -> list[Date]:
    days = (
        start_date + TimeDelta(days=offset)
        for offset in range((end_date - start_date).days + 1)
    )
    return [day for day in days if day.weekday() < 5]


def get_trading_days(
    start_date: Date,
    end_date: Date,
    calendar: str | mcal.MarketCalendar = TradingCalendar.EUREX,
) -> list[Date]:
    market = mcal.get_calendar(calendar) if isinstance(calendar, str) else calendar
    return [session.date() for session in market.valid_days(start_date, end_date)]
