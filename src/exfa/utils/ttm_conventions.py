from enum import Enum


class TTM(float, Enum):
    ACT_360 = 30.0 / 360.0
    ACT_365 = 30.0 / 365.0
