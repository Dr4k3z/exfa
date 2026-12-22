from asyncio import AbstractEventLoop, Semaphore, TaskGroup, get_running_loop
from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol

from lseg.data.session import Session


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


class ContentExecutor:
    def __init__(self, max_concurrency: int = 5) -> None:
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
            async with semaphore:
                return await definition.get_data_async(session=session)
        finally:
            self._pending -= 1

    def ensure_idle(self) -> None:
        if self._pending:
            raise RuntimeError("Await all outstanding requests before closing LSEG")

    def reset(self) -> None:
        self.ensure_idle()
        self._loop = None
        self._semaphore = None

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
