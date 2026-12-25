from __future__ import annotations

import random
from collections import Counter

import pytest

from lob import (
    LimitOrderBook,
    Order,
    OrderType,
    Side,
    Trade,
    UnknownOrderError,
)


def limit(order_id: int, side: Side, quantity: int, price: int) -> Order:
    return Order(order_id, side, OrderType.LIMIT, quantity, price)


def ioc(order_id: int, side: Side, quantity: int, price: int) -> Order:
    return Order(order_id, side, OrderType.IOC, quantity, price)


def market(order_id: int, side: Side, quantity: int) -> Order:
    return Order(order_id, side, OrderType.MARKET, quantity)


@pytest.fixture
def book() -> LimitOrderBook:
    return LimitOrderBook()


# -- priority -------------------------------------------------------------


def test_empty_book_queries(book):
    assert (book.best_bid, book.best_ask, book.spread, book.mid_price) == (None,) * 4


def test_top_of_book(book):
    book.submit(limit(1, Side.BID, 5, 99))
    book.submit(limit(2, Side.ASK, 5, 102))
    assert (book.best_bid, book.best_ask, book.spread) == (99, 102, 3)
    assert book.mid_price == 100.5


def test_fifo_at_same_price(book):
    for order_id in (1, 2, 3):
        book.submit(limit(order_id, Side.ASK, 5, 100))
    result = book.submit(market(4, Side.BID, 12))
    assert [(t.maker_id, t.quantity) for t in result.trades] == [(1, 5), (2, 5), (3, 2)]
    assert book.queue(Side.ASK, 100) == [(3, 3)]


def test_partial_fill_keeps_queue_position(book):
    book.submit(limit(1, Side.BID, 10, 100))
    book.submit(limit(2, Side.BID, 10, 100))
    book.submit(market(3, Side.ASK, 4))
    assert book.queue(Side.BID, 100) == [(1, 6), (2, 10)]


def test_better_price_beats_earlier_time(book):
    book.submit(limit(1, Side.BID, 5, 99))
    book.submit(limit(2, Side.BID, 5, 100))
    result = book.submit(market(3, Side.ASK, 5))
    assert result.trades == (Trade(2, 3, Side.ASK, 100, 5),)


def test_partial_fills_across_levels_at_maker_prices(book):
    book.submit(limit(1, Side.ASK, 3, 101))
    book.submit(limit(2, Side.ASK, 3, 102))
    book.submit(limit(3, Side.ASK, 3, 103))
    result = book.submit(limit(4, Side.BID, 8, 105))
    assert [(t.price, t.quantity) for t in result.trades] == [(101, 3), (102, 3), (103, 2)]
    assert (result.filled, result.resting, result.cancelled) == (8, 0, 0)
    assert book.depth(Side.ASK) == [(103, 1)]


def test_crossing_limit_rests_remainder(book):
    book.submit(limit(1, Side.ASK, 3, 101))
    book.submit(limit(2, Side.ASK, 3, 103))
    result = book.submit(limit(3, Side.BID, 10, 102))
    assert (result.filled, result.resting, result.cancelled) == (3, 7, 0)
    assert (book.best_bid, book.best_ask) == (102, 103)
    book.check_invariants()


# -- IOC and market -------------------------------------------------------


def test_ioc_fills_available_and_cancels_remainder(book):
    book.submit(limit(1, Side.ASK, 4, 100))
    book.submit(limit(2, Side.ASK, 4, 102))
    result = book.submit(ioc(3, Side.BID, 10, 101))
    assert (result.filled, result.resting, result.cancelled) == (4, 0, 6)
    assert 3 not in book
    assert book.depth(Side.ASK) == [(102, 4)]
    assert book.best_bid is None


def test_ioc_that_does_not_cross_is_cancelled(book):
    book.submit(limit(1, Side.BID, 4, 99))
    result = book.submit(ioc(2, Side.ASK, 4, 100))
    assert (result.trades, result.cancelled) == ((), 4)
    assert book.depth(Side.BID) == [(99, 4)]


def test_market_order_on_empty_book_is_cancelled(book):
    result = book.submit(market(1, Side.BID, 5))
    assert (result.filled, result.resting, result.cancelled) == (0, 0, 5)
    assert len(book) == 0


# -- cancel ---------------------------------------------------------------


def test_cancel_resting_order(book):
    book.submit(limit(1, Side.BID, 5, 100))
    assert book.cancel(1) == 5
    assert book.best_bid is None
    book.check_invariants()


def test_cancel_middle_of_queue_preserves_order(book):
    for order_id in (1, 2, 3):
        book.submit(limit(order_id, Side.BID, 5, 100))
    book.cancel(2)
    assert book.queue(Side.BID, 100) == [(1, 5), (3, 5)]


def test_cancel_nonexistent_raises(book):
    with pytest.raises(UnknownOrderError):
        book.cancel(42)


def test_cancel_twice_raises(book):
    book.submit(limit(1, Side.BID, 5, 100))
    book.cancel(1)
    with pytest.raises(UnknownOrderError):
        book.cancel(1)


def test_cancel_filled_order_raises(book):
    book.submit(limit(1, Side.ASK, 5, 100))
    book.submit(market(2, Side.BID, 5))
    with pytest.raises(UnknownOrderError):
        book.cancel(1)


def test_cancel_partially_filled_returns_remainder(book):
    book.submit(limit(1, Side.ASK, 10, 100))
    book.submit(market(2, Side.BID, 3))
    assert book.remaining(1) == 7
    assert book.cancel(1) == 7
    assert book.best_ask is None


# -- validation -----------------------------------------------------------


@pytest.mark.parametrize(
    ("quantity", "price", "error"),
    [
        (0, 100, ValueError),
        (-1, 100, ValueError),
        (1.5, 100, TypeError),
        (True, 100, TypeError),
        (1, 0, ValueError),
        (1, -5, ValueError),
        (1, 100.0, TypeError),
        (1, None, TypeError),
    ],
)
def test_invalid_limit_orders_rejected(quantity, price, error):
    with pytest.raises(error):
        Order(1, Side.BID, OrderType.LIMIT, quantity, price)


def test_market_order_with_price_rejected():
    with pytest.raises(ValueError):
        Order(1, Side.BID, OrderType.MARKET, 1, 100)


def test_duplicate_order_id_rejected_even_after_cancel(book):
    book.submit(limit(1, Side.BID, 5, 100))
    book.cancel(1)
    with pytest.raises(ValueError):
        book.submit(limit(1, Side.BID, 5, 100))


# -- randomized property test ---------------------------------------------


class ReferenceBook:
    """Deliberately naive O(n) matcher: obviously correct, used as an oracle."""

    def __init__(self) -> None:
        self.orders: list[list] = []  # [order_id, side, price, remaining], by arrival

    def submit(self, order: Order) -> list[Trade]:
        sign = 1 if order.side is Side.BID else -1
        remaining = order.quantity
        trades = []
        while remaining:
            crossing = [
                o
                for o in self.orders
                if o[1] is not order.side
                and (order.price is None or sign * o[2] <= sign * order.price)
            ]
            if not crossing:
                break
            # min() returns the first of equal keys, which is time priority.
            maker = min(crossing, key=lambda o: sign * o[2])
            quantity = min(remaining, maker[3])
            trades.append(
                Trade(maker[0], order.order_id, order.side, maker[2], quantity)
            )
            remaining -= quantity
            maker[3] -= quantity
            if not maker[3]:
                self.orders.remove(maker)
        if remaining and order.order_type is OrderType.LIMIT:
            self.orders.append([order.order_id, order.side, order.price, remaining])
        return trades

    def cancel(self, order_id: int) -> int:
        record = next(o for o in self.orders if o[0] == order_id)
        self.orders.remove(record)
        return record[3]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_events_preserve_invariants_and_quantity(seed):
    rng = random.Random(seed)
    book, reference = LimitOrderBook(), ReferenceBook()
    submitted: dict[int, int] = {}
    filled: Counter[int] = Counter()
    cancelled: Counter[int] = Counter()
    events: Counter[str] = Counter()

    for order_id in range(5_000):
        if reference.orders and rng.random() < 0.25:
            target = rng.choice(reference.orders)[0]
            quantity = book.cancel(target)
            assert quantity == reference.cancel(target)
            cancelled[target] += quantity
            events["cancel"] += 1
        else:
            order_type = rng.choices(list(OrderType), weights=[7, 1, 2])[0]
            price = None if order_type is OrderType.MARKET else rng.randint(95, 105)
            order = Order(
                order_id, rng.choice(list(Side)), order_type, rng.randint(1, 20), price
            )
            result = book.submit(order)
            assert list(result.trades) == reference.submit(order)
            assert order.quantity == result.filled + result.resting + result.cancelled

            submitted[order_id] = order.quantity
            cancelled[order_id] += result.cancelled
            for trade in result.trades:
                filled[trade.maker_id] += trade.quantity
                filled[trade.taker_id] += trade.quantity
                events["trade"] += 1
            events[order_type.value] += 1

        book.check_invariants()

    # Conservation per order: nothing is created or lost.
    for order_id, quantity in submitted.items():
        resting = book.remaining(order_id) if order_id in book else 0
        assert quantity == filled[order_id] + cancelled[order_id] + resting

    # Guard against a vacuous pass if the event mix is ever changed.
    for kind in ("limit", "market", "ioc", "cancel", "trade"):
        assert events[kind] > 100, kind
