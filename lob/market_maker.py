"""Quoting strategies and the cancel-then-post quote lifecycle."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from .book import LimitOrderBook
from .order import Order, OrderType, Side


@dataclass(frozen=True, slots=True)
class Quote:
    bid: int
    ask: int


class MarketMaker(ABC):
    """A strategy only chooses prices; QuoteManager owns the orders."""

    def __init__(self, half_spread: float) -> None:
        # At least one tick guarantees floor(r - h) < ceil(r + h).
        if not half_spread >= 1:
            raise ValueError("half_spread must be at least 1 tick")
        self.half_spread = half_spread

    @abstractmethod
    def reservation_price(self, mid: float, inventory: int) -> float:
        """The price the strategy centres its quotes on."""

    def quote(self, mid: float, inventory: int) -> Quote:
        centre = self.reservation_price(mid, inventory)
        # Round outward so rounding never narrows the requested spread.
        return Quote(
            math.floor(centre - self.half_spread),
            math.ceil(centre + self.half_spread),
        )


class NaiveSymmetricMM(MarketMaker):
    def reservation_price(self, mid: float, inventory: int) -> float:
        return mid


class InventorySkewMM(MarketMaker):
    """r = s - q * gamma * sigma^2.

    Simplified from Avellaneda-Stoikov: the (T - t) horizon term is dropped
    because this market has no terminal time, and the half spread stays fixed
    so that skew is the only difference from the naive strategy.
    """

    def __init__(self, half_spread: float, gamma: float, sigma: float) -> None:
        super().__init__(half_spread)
        if gamma < 0 or sigma < 0:
            raise ValueError("gamma and sigma must be non-negative")
        self.gamma = gamma
        self.sigma = sigma

    def reservation_price(self, mid: float, inventory: int) -> float:
        return mid - inventory * self.gamma * self.sigma**2


class QuoteManager:
    """Keeps at most one bid and one ask of the market maker on the book."""

    def __init__(
        self,
        book: LimitOrderBook,
        strategy: MarketMaker,
        ids: Iterator[int],
        size: int,
        initial_mid: float,
    ) -> None:
        self.book = book
        self.strategy = strategy
        self.size = size
        self.last_mid = float(initial_mid)
        self.live: list[int] = []
        self.all_ids: set[int] = set()
        self._ids = ids

    def cancel_all(self) -> None:
        for order_id in self.live:
            # A fully filled quote has already left the book.
            if order_id in self.book:
                self.book.cancel(order_id)
        self.live.clear()

    def refresh(self, inventory: int) -> Quote:
        # Cancel first: it rules out self-trading, and the mid read below then
        # reflects only other participants.
        self.cancel_all()
        mid = self.book.mid_price
        if mid is not None:
            self.last_mid = mid

        quote = self.strategy.quote(self.last_mid, inventory)
        bid, ask = quote.bid, quote.ask
        # Post-only: a heavily skewed quote must not take liquidity.
        if self.book.best_ask is not None:
            bid = min(bid, self.book.best_ask - 1)
        if self.book.best_bid is not None:
            ask = max(ask, self.book.best_bid + 1)

        for side, price in ((Side.BID, bid), (Side.ASK, ask)):
            if price <= 0:
                continue
            order_id = next(self._ids)
            result = self.book.submit(
                Order(order_id, side, OrderType.LIMIT, self.size, price)
            )
            if result.trades:
                raise RuntimeError("post-only quote traded on entry")
            self.all_ids.add(order_id)
            self.live.append(order_id)
        return Quote(bid, ask)
