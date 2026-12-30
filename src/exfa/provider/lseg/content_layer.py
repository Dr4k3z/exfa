import asyncio
from asyncio import AbstractEventLoop, Semaphore, TaskGroup, get_running_loop
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Sequence
from email.utils import parsedate_to_datetime
from random import uniform
from time import monotonic, time
from typing import Protocol

import httpx
from lseg.data.errors import LDError, SessionError
from lseg.data.session import Session

from exfa.utils import logger


class ContentData(Protocol):
    @property
    def raw(self) -> object: ...


class ContentResponse(Protocol):
    @property
    def is_success(self) -> bool: ...

    @property
    def errors(self) -> Sequence[object] | None: ...

    @property
    def data(self) -> ContentData: ...


class ContentDefinition(Protocol):
    def get_data(self, *, session: Session) -> ContentResponse: ...

    def get_data_async(self, *, session: Session) -> Awaitable[ContentResponse]: ...


def compute_retry_delay(attempt: int, retry_after: str | None) -> float:
    delay = float(2 ** min(attempt, 6)) + uniform(0, 0.5)
    if retry_after is None:
        return delay
    if retry_after.isdigit():
        return max(delay, float(retry_after))
    try:
        return max(delay, parsedate_to_datetime(retry_after).timestamp() - time())
    except ValueError, OverflowError:
        return delay


class ContentExecutor:
    def __init__(
        self,
        max_concurrency: int = 5,
        requests_per_second: float | None = None,
        max_retries: int = 0,
    ) -> None:
        if max_concurrency < 1 or max_retries < 0:
            raise ValueError("Invalid concurrency or retry count")
        if requests_per_second is not None and not 0 < requests_per_second < float("inf"):
            raise ValueError("Request rate must be finite and positive")
        self.interval = 1 / requests_per_second if requests_per_second is not None else 0
        self.max_retries = max_retries
        self.next_request = 0.0
        self.retries = 0
        self.throttles = 0
        self.max_concurrency = max_concurrency
        self._loop: AbstractEventLoop | None = None
        self._semaphore: Semaphore | None = None
        self._pending = 0

    def execute(self, definition: ContentDefinition, session: Session) -> ContentResponse:
        if self._pending:
            raise RuntimeError("Cannot mix synchronous and pending async requests")
        return definition.get_data(session=session)

    async def execute_async(
        self, definition: ContentDefinition, session: Session
    ) -> ContentResponse:
        loop = get_running_loop()
        if self._loop is None:
            self._loop = loop
            self._semaphore = Semaphore(self.max_concurrency)
        elif self._loop is not loop:
            raise RuntimeError("Use an open provider with one asyncio event loop")

        semaphore = self._semaphore
        assert semaphore is not None

        self._pending += 1
        try:
            attempt = 0
            while True:
                async with semaphore:
                    while (delay := self.next_request - monotonic()) > 0:
                        await asyncio.sleep(delay)
                    self.next_request = monotonic() + self.interval
                    try:
                        response = await definition.get_data_async(session=session)
                        if not response.is_success and bool(response.errors):
                            first = response.errors[0]
                            raise LDError(code=getattr(first, "code", 0), message=str(first))
                        return response
                    except SessionError:
                        raise
                    except (LDError, httpx.HTTPError, TimeoutError) as error:
                        response_info = getattr(error, "response", None)
                        status = str(
                            getattr(response_info, "status_code", None)
                            or getattr(error, "code", "")
                        )
                        transient = isinstance(error, (httpx.TransportError, TimeoutError))
                        if not transient and status not in {"429", "503", "502", "504", "408"}:
                            raise
                        retry_after = getattr(response_info, "headers", {}).get("Retry-After")
                        delay = compute_retry_delay(attempt, retry_after)
                        if status == "429":
                            self.throttles += 1
                            self.next_request = max(self.next_request, monotonic() + delay)
                        if attempt == self.max_retries:
                            raise
                        attempt += 1
                        self.retries += 1
                        logger.warning(
                            f"LSEG {status or type(error).__name__}, retrying in {delay:.1f}s"
                        )
                await asyncio.sleep(delay)
        finally:
            self._pending -= 1

    def ensure_idle(self) -> None:
        if self._pending:
            raise RuntimeError("Await all outstanding requests before closing LSEG")

    def reset(self) -> None:
        self.ensure_idle()
        self._loop = None
        self._semaphore = None

    async def iter_completed[P, R](
        self, operation: Callable[[P], Awaitable[R]], items: Iterable[P]
    ) -> AsyncGenerator[R]:
        """
        Keep a bounded set of operations running and yield results in completion order.
        """

        iterator = iter(items)

        async def run(item: P) -> R:
            return await operation(item)

        tasks: set[asyncio.Task[R]] = set()
        try:
            while True:
                while len(tasks) < self.max_concurrency:
                    try:
                        item = next(iterator)
                    except StopIteration:
                        break
                    tasks.add(asyncio.create_task(run(item)))
                if not tasks:
                    return
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    tasks.remove(task)
                    yield task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def map[P, R](
        self, operation: Callable[[P], Awaitable[R]], items: Sequence[P]
    ) -> list[R]:
        indexed = iter(enumerate(items))
        results: dict[int, R] = {}

        async def worker() -> None:
            for index, item in indexed:
                results[index] = await operation(item)

        async with TaskGroup() as group:
            for _ in range(min(len(items), self.max_concurrency)):
                group.create_task(worker())

        return [results[index] for index in range(len(items))]
