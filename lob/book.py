"""Price-time priority limit order book."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import OrderedDict
from dataclasses import dataclass

from .order import Order, OrderType, Side, Trade


class UnknownOrderError(KeyError):
    """Raised when cancelling an order that is not resting."""


class InvariantViolation(RuntimeError):
    """Raised when the book's internal state is inconsistent."""


@dataclass(frozen=True, slots=True)
class SubmitResult:
    """Outcome of one submission.

    order.quantity == filled + resting + cancelled
    """

    trades: tuple[Trade, ...]
    resting: int
    cancelled: int

    @property
    def filled(self) -> int:
        return sum(trade.quantity for trade in self.trades)


@dataclass(slots=True)
class _Resting:
    order_id: int
    side: Side
    price: int
    remaining: int


# OrderedDict gives FIFO iteration, O(1) access to the head and O(1) removal
# from the middle. A deque would make cancel O(n) or require tombstones.
_Level = OrderedDict[int, _Resting]


class _BookSide:
    """Price levels for one side.

    Keys are price * sign, kept sorted ascending, so the best price is always
    the last element: highest bid (sign=+1) or lowest ask (sign=-1).
    """

    def __init__(self, sign: int) -> None:
        self.sign = sign
        self.keys: list[int] = []
        self.levels: dict[int, _Level] = {}

    def best_price(self) -> int | None:
        return self.sign * self.keys[-1] if self.keys else None

    def add(self, order: _Resting) -> None:
        level = self.levels.get(order.price)
        if level is None:
            level = self.levels[order.price] = OrderedDict()
            insort(self.keys, self.sign * order.price)
        level[order.order_id] = order

    def remove(self, order: _Resting) -> None:
        level = self.levels[order.price]
        del level[order.order_id]
        if not level:
            # Delete empty levels eagerly: there is never a stale best price.
            del self.levels[order.price]
            del self.keys[bisect_left(self.keys, self.sign * order.price)]


class LimitOrderBook:
    def __init__(self) -> None:
        self._sides = {Side.BID: _BookSide(+1), Side.ASK: _BookSide(-1)}
        self._index: dict[int, _Resting] = {}
        self._seen_ids: set[int] = set()

    # -- commands ---------------------------------------------------------

    def submit(self, order: Order) -> SubmitResult:
        # IDs are never reusable, otherwise trade records become ambiguous.
        if order.order_id in self._seen_ids:
            raise ValueError(f"duplicate order_id {order.order_id}")
        self._seen_ids.add(order.order_id)

        trades, remaining = self._match(order)

        resting = cancelled = 0
        if remaining and order.order_type is OrderType.LIMIT:
            assert order.price is not None  # guaranteed by Order validation
            record = _Resting(order.order_id, order.side, order.price, remaining)
            self._sides[order.side].add(record)
            self._index[order.order_id] = record
            resting = remaining
        else:
            cancelled = remaining  # unfilled MARKET / IOC quantity never rests
        return SubmitResult(tuple(trades), resting, cancelled)

    def cancel(self, order_id: int) -> int:
        """Remove a resting order and return the quantity cancelled."""
        record = self._index.pop(order_id, None)
        if record is None:
            raise UnknownOrderError(order_id)
        self._sides[record.side].remove(record)
        return record.remaining

    def _match(self, taker: Order) -> tuple[list[Trade], int]:
        opposite = self._sides[taker.side.opposite]
        remaining = taker.quantity
        trades: list[Trade] = []

        while remaining:
            price = opposite.best_price()
            if price is None or not self._crosses(taker, price):
                break
            maker = next(iter(opposite.levels[price].values()))
            quantity = min(remaining, maker.remaining)
            trades.append(
                Trade(maker.order_id, taker.order_id, taker.side, price, quantity)
            )
            remaining -= quantity
            maker.remaining -= quantity  # a partial fill keeps queue position
            if not maker.remaining:
                del self._index[maker.order_id]
                opposite.remove(maker)

        return trades, remaining

    @staticmethod
    def _crosses(taker: Order, price: int) -> bool:
        if taker.price is None:
            return True
        if taker.side is Side.BID:
            return price <= taker.price
        return price >= taker.price

    # -- queries ----------------------------------------------------------

    @property
    def best_bid(self) -> int | None:
        return self._sides[Side.BID].best_price()

    @property
    def best_ask(self) -> int | None:
        return self._sides[Side.ASK].best_price()

    @property
    def spread(self) -> int | None:
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else ask - bid

    @property
    def mid_price(self) -> float | None:
        """Derived statistic, possibly a half tick. Never an order price."""
        bid, ask = self.best_bid, self.best_ask
        return None if bid is None or ask is None else (bid + ask) / 2

    def __contains__(self, order_id: object) -> bool:
        return order_id in self._index

    def __len__(self) -> int:
        return len(self._index)

    def remaining(self, order_id: int) -> int:
        record = self._index.get(order_id)
        if record is None:
            raise UnknownOrderError(order_id)
        return record.remaining

    def depth(self, side: Side) -> list[tuple[int, int]]:
        """(price, total quantity) per level, best price first."""
        book_side = self._sides[side]
        result = []
        for key in reversed(book_side.keys):
            price = book_side.sign * key
            total = sum(o.remaining for o in book_side.levels[price].values())
            result.append((price, total))
        return result

    def queue(self, side: Side, price: int) -> list[tuple[int, int]]:
        """(order_id, remaining) at one price, in time priority."""
        level = self._sides[side].levels.get(price, {})
        return [(o.order_id, o.remaining) for o in level.values()]

    # -- verification -----------------------------------------------------

    def check_invariants(self) -> None:
        """O(n) full consistency check, intended for tests."""

        def require(condition: bool, message: str) -> None:
            if not condition:
                raise InvariantViolation(message)

        bid, ask = self.best_bid, self.best_ask
        if bid is not None and ask is not None:
            require(bid < ask, f"crossed book: bid {bid} >= ask {ask}")

        resting = 0
        for side, book_side in self._sides.items():
            expected = sorted(book_side.sign * p for p in book_side.levels)
            require(book_side.keys == expected, f"{side} price keys out of sync")
            for price, level in book_side.levels.items():
                require(bool(level), f"empty level at {price}")
                for order_id, record in level.items():
                    require(record.remaining > 0, f"order {order_id} has no quantity")
                    require(
                        (record.order_id, record.side, record.price)
                        == (order_id, side, price),
                        f"order {order_id} is filed in the wrong place",
                    )
                    require(
                        self._index.get(order_id) is record,
                        f"order {order_id} missing from index",
                    )
                    resting += 1
        require(resting == len(self._index), "index holds orders not on the book")
