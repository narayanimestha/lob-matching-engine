"""Matching engine throughput and latency on a synthetic order stream."""

from __future__ import annotations

import argparse
import platform
import random
import time

import numpy as np

from lob import LimitOrderBook, Order, OrderType, Side

Message = Order | int  # an int is a cancel of that order_id


def generate(orders: int, seed: int) -> list[Message]:
    """Build the stream up front, using a dry-run book so cancels are valid."""
    rng = random.Random(seed)
    book = LimitOrderBook()
    resting: list[int] = []
    messages: list[Message] = []
    mid = 10_000

    for order_id in range(orders):
        while resting and rng.random() < 0.25:
            index = rng.randrange(len(resting))
            resting[index], resting[-1] = resting[-1], resting[index]
            target = resting.pop()
            if target in book:
                book.cancel(target)
                messages.append(target)

        mid = max(1_000, mid + rng.randint(-1, 1))
        side = rng.choice((Side.BID, Side.ASK))
        order_type = rng.choices(list(OrderType), weights=[8, 1, 1])[0]
        price = None
        if order_type is not OrderType.MARKET:
            offset = rng.randint(-2, 50)  # negative offsets cross the mid
            price = mid - offset if side is Side.BID else mid + offset
        order = Order(order_id, side, order_type, rng.randint(1, 100), price)
        messages.append(order)
        if book.submit(order).resting:
            resting.append(order_id)
    return messages


def apply(book: LimitOrderBook, message: Message) -> None:
    if isinstance(message, int):
        book.cancel(message)
    else:
        book.submit(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.orders <= 0:
        parser.error("--orders must be positive")

    messages = generate(args.orders, args.seed)

    # Throughput and latency use separate passes so that per-message timer
    # calls do not depress the throughput figure.
    book = LimitOrderBook()
    start = time.perf_counter()
    for message in messages:
        apply(book, message)
    elapsed = time.perf_counter() - start

    book = LimitOrderBook()
    latencies = np.empty(len(messages), dtype=np.int64)
    for i, message in enumerate(messages):
        begin = time.perf_counter_ns()
        apply(book, message)
        latencies[i] = time.perf_counter_ns() - begin

    p50, p99 = np.percentile(latencies, [50, 99])
    cancels = sum(isinstance(m, int) for m in messages)
    print(f"Python {platform.python_version()} | {platform.system()} {platform.machine()}")
    print(f"orders: {args.orders:,}  cancels: {cancels:,}  resting at end: {len(book):,}")
    print(f"throughput: {args.orders / elapsed:,.0f} orders/sec")
    print(f"            {len(messages) / elapsed:,.0f} messages/sec (incl. cancels)")
    print(f"latency per message: p50 {p50 / 1000:.2f} us  p99 {p99 / 1000:.2f} us")


if __name__ == "__main__":
    main()
