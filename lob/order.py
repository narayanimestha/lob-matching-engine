"""Order and trade value types. All prices are integer ticks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Side(Enum):
    BID = "bid"
    ASK = "ask"

    @property
    def opposite(self) -> Side:
        return Side.ASK if self is Side.BID else Side.BID


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"
    IOC = "ioc"


def _require_positive_int(name: str, value: object) -> None:
    # bool is a subclass of int, so True would otherwise pass as quantity 1.
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True, slots=True)
class Order:
    """An incoming instruction.

    Frozen so that a caller holding a reference cannot mutate book state; the
    book tracks remaining quantity in its own records.
    """

    order_id: int
    side: Side
    order_type: OrderType
    quantity: int
    price: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.order_id, int) or isinstance(self.order_id, bool):
            raise TypeError("order_id must be an int")
        if not isinstance(self.side, Side):
            raise TypeError("side must be a Side")
        if not isinstance(self.order_type, OrderType):
            raise TypeError("order_type must be an OrderType")
        _require_positive_int("quantity", self.quantity)
        if self.order_type is OrderType.MARKET:
            if self.price is not None:
                raise ValueError("market orders must not carry a price")
        else:
            _require_positive_int("price", self.price)


@dataclass(frozen=True, slots=True)
class Trade:
    """One fill. It always prints at the resting (maker) order's price."""

    maker_id: int
    taker_id: int
    taker_side: Side
    price: int
    quantity: int
