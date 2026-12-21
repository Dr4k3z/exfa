from collections.abc import Iterator
from typing import NotRequired, TypedDict

from pydantic import TypeAdapter

from exfa.utils import logger

type LsegValue = str | int | float | None


class LsegHeader(TypedDict):
    name: str
    type: str


class LsegUnivese(TypedDict):
    ric: str


class LsegHistoricalPayload(TypedDict):
    universe: LsegUnivese
    headers: list[LsegHeader]
    data: list[list[LsegValue]]
    status: NotRequired[dict[str, object]]


class LsegErrorPayload(TypedDict):
    universe: LsegUnivese
    status: dict[str, object]


LSEG_PAYLOAD_ADAPTER = TypeAdapter(LsegHistoricalPayload)
LSEG_ERROR_ADAPTER = TypeAdapter(LsegErrorPayload)


def iter_lseg_payloads(
    raw: object,
) -> Iterator[LsegHistoricalPayload]:
    if isinstance(raw, list):
        for item in raw:
            yield from iter_lseg_payloads(item)

    elif isinstance(raw, dict):
        if "headers" in raw or "data" in raw:
            yield LSEG_PAYLOAD_ADAPTER.validate_python(raw)

        else:
            error = LSEG_ERROR_ADAPTER.validate_python(raw)
            logger.warning(
                f"LSEG request failed for {error['universe']['ric']}: {error['status']}"
            )

    else:
        raise TypeError(f"Unexpected LSEG payload type: {type(raw).__name__}")
