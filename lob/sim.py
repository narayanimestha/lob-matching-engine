"""Seeded discrete-event market simulation.

Run: python -m lob.sim --seed 42
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import math
import random
from dataclasses import dataclass, field

from .book import LimitOrderBook
from .market_maker import InventorySkewMM, MarketMaker, NaiveSymmetricMM, QuoteManager
from .order import Order, OrderType, Side


@dataclass(frozen=True, slots=True)
class SimConfig:
    seed: int = 42
    steps: int = 20_000
    step_length: int = 1_000  # integer time units, so event ordering is exact
    start_price: int = 10_000
    sigma: float = 1.5  # fair value diffusion, ticks per step
    jump_probability: float = 0.005
    jump_min: int = 10
    jump_max: int = 30
    public_lag: int = 20  # steps by which noise traders' reference price lags
    noise_per_step: float = 4.0
    noise_lifetime_steps: float = 10.0
    informed_per_step: float = 0.3
    informed_edge: int = 1
    mm_size: int = 5
    half_spread: float = 3.0
    gamma: float = 0.02

    def __post_init__(self) -> None:
        if self.steps <= 0 or self.step_length <= 0:
            raise ValueError("steps and step_length must be positive")
        if self.start_price <= 0 or self.mm_size <= 0:
            raise ValueError("start_price and mm_size must be positive")
        if self.noise_per_step <= 0 or self.informed_per_step <= 0:
            raise ValueError("arrival rates must be positive")


@dataclass(slots=True)
class SimResult:
    """PnL is in ticks, marked to the latent fair value."""

    pnl: list[int] = field(default_factory=list)
    inventory: list[int] = field(default_factory=list)
    fair: list[int] = field(default_factory=list)
    cash: int = 0
    final_inventory: int = 0
    spread_capture: float = 0.0  # versus the mid the MM quoted around
    fill_edge: int = 0  # versus fair value at fill time
    inventory_pnl: int = 0  # revaluation of held inventory
    volume: int = 0
    informed_volume: int = 0
    self_trades: int = 0
    mm_trades: int = 0

    @property
    def final_pnl(self) -> int:
        return self.pnl[-1]

    @property
    def max_drawdown(self) -> int:
        peak = worst = 0
        for value in self.pnl:
            peak = max(peak, value)
            worst = max(worst, peak - value)
        return worst

    def summary(self) -> dict[str, float]:
        return {
            "final_pnl": self.final_pnl,
            "max_drawdown": self.max_drawdown,
            "spread_capture": self.spread_capture,
            "fill_edge": self.fill_edge,
            "inventory_pnl": self.inventory_pnl,
            "volume": self.volume,
            "informed_share": self.informed_volume / self.volume if self.volume else 0.0,
            "mean_abs_inventory": sum(map(abs, self.inventory)) / len(self.inventory),
            "max_abs_inventory": max(map(abs, self.inventory)),
            "final_inventory": self.final_inventory,
            "self_trades": self.self_trades,
        }


class Simulator:
    def __init__(self, config: SimConfig, strategy: MarketMaker) -> None:
        self.config = config
        self.book = LimitOrderBook()
        self.ids = itertools.count(1)
        self.mm = QuoteManager(
            self.book, strategy, self.ids, config.mm_size, config.start_price
        )
        # One stream per exogenous source. Every strategy run with the same seed
        # then sees the same fair path and arrivals (common random numbers).
        self.fair_rng = random.Random(f"{config.seed}:fair")
        self.noise_rng = random.Random(f"{config.seed}:noise")
        self.informed_rng = random.Random(f"{config.seed}:informed")

        self.fair = config.start_price
        self.fair_history = [config.start_price]
        self.quote_mid = float(config.start_price)
        self.result = SimResult()
        self._events: list[tuple[int, int, str, int]] = []
        self._sequence = itertools.count()  # deterministic tie-break

    # -- event loop -------------------------------------------------------

    def _schedule(self, time: int, kind: str, data: int = 0) -> None:
        heapq.heappush(self._events, (time, next(self._sequence), kind, data))

    def _arrival(self, rng: random.Random, per_step: float) -> int:
        return max(1, round(rng.expovariate(per_step) * self.config.step_length))

    def run(self) -> SimResult:
        cfg = self.config
        end = cfg.steps * cfg.step_length
        self._schedule(0, "quote")
        self._schedule(cfg.step_length, "fair")
        self._schedule(self._arrival(self.noise_rng, cfg.noise_per_step), "noise")
        self._schedule(
            self._arrival(self.informed_rng, cfg.informed_per_step), "informed"
        )

        while self._events:
            time, _, kind, data = heapq.heappop(self._events)
            if time > end:
                break
            if kind == "fair":
                self._on_fair(time)
            elif kind == "noise":
                self._on_noise(time)
            elif kind == "informed":
                self._on_informed(time)
            elif kind == "quote":
                self._on_quote(time)
            elif kind == "expire":
                if data in self.book:
                    self.book.cancel(data)
            else:
                raise RuntimeError(f"unknown event {kind}")
        return self.result

    # -- events -----------------------------------------------------------

    def _on_fair(self, time: int) -> None:
        cfg, rng = self.config, self.fair_rng
        move = round(rng.gauss(0.0, cfg.sigma))
        if rng.random() < cfg.jump_probability:
            move += rng.choice((-1, 1)) * rng.randint(cfg.jump_min, cfg.jump_max)
        new_fair = max(1, self.fair + move)

        self.result.inventory_pnl += self.result.final_inventory * (new_fair - self.fair)
        self.fair = new_fair
        self.fair_history.append(new_fair)
        self._schedule(time + cfg.step_length, "fair")

    def _on_noise(self, time: int) -> None:
        cfg, rng = self.config, self.noise_rng
        # Draw everything up front so the stream never depends on book state.
        side = rng.choice((Side.BID, Side.ASK))
        is_market = rng.random() < 0.15
        quantity = rng.randint(1, 5)
        offset = rng.randint(1, 12)
        lifetime = self._arrival(rng, 1.0 / cfg.noise_lifetime_steps)
        self._schedule(time + self._arrival(rng, cfg.noise_per_step), "noise")

        order_id = next(self.ids)
        if is_market:
            self._submit(Order(order_id, side, OrderType.MARKET, quantity))
            return
        # Anchor to a lagged public price. Anchoring to the book mid would let
        # the MM's own skew drag the whole market with it.
        lag = min(cfg.public_lag, len(self.fair_history) - 1)
        reference = self.fair_history[-1 - lag]
        price = reference - offset if side is Side.BID else reference + offset
        self._submit(Order(order_id, side, OrderType.LIMIT, quantity, max(1, price)))
        self._schedule(time + lifetime, "expire", order_id)

    def _on_informed(self, time: int) -> None:
        cfg, rng = self.config, self.informed_rng
        quantity = rng.randint(1, 10)
        self._schedule(time + self._arrival(rng, cfg.informed_per_step), "informed")

        ask, bid = self.book.best_ask, self.book.best_bid
        if ask is not None and self.fair - ask >= cfg.informed_edge:
            side, limit = Side.BID, self.fair - cfg.informed_edge
        elif bid is not None and bid - self.fair >= cfg.informed_edge:
            side, limit = Side.ASK, self.fair + cfg.informed_edge
        else:
            return
        if limit > 0:
            order = Order(next(self.ids), side, OrderType.IOC, quantity, limit)
            self._submit(order, informed=True)

    def _on_quote(self, time: int) -> None:
        # Quotes then stay stale for a full step: the source of adverse selection.
        self.mm.refresh(self.result.final_inventory)
        self.quote_mid = self.mm.last_mid
        r = self.result
        r.pnl.append(r.cash + r.final_inventory * self.fair)
        r.inventory.append(r.final_inventory)
        r.fair.append(self.fair)
        self._schedule(time + self.config.step_length, "quote")

    # -- execution and accounting -----------------------------------------

    def _submit(self, order: Order, informed: bool = False) -> None:
        r = self.result
        for trade in self.book.submit(order).trades:
            maker_is_mm = trade.maker_id in self.mm.all_ids
            taker_is_mm = trade.taker_id in self.mm.all_ids
            if maker_is_mm and taker_is_mm:
                r.self_trades += 1
                raise RuntimeError("self-trade")
            if not maker_is_mm:
                continue  # the MM is post-only, so it is never the taker
            # +1 when the MM buys (its resting bid was hit).
            direction = -1 if trade.taker_side is Side.BID else 1
            r.cash -= direction * trade.price * trade.quantity
            r.final_inventory += direction * trade.quantity
            r.fill_edge += direction * (self.fair - trade.price) * trade.quantity
            r.spread_capture += (
                direction * (self.quote_mid - trade.price) * trade.quantity
            )
            r.volume += trade.quantity
            r.mm_trades += 1
            if informed:
                r.informed_volume += trade.quantity


def make_strategy(name: str, config: SimConfig) -> MarketMaker:
    if name == "naive":
        return NaiveSymmetricMM(config.half_spread)
    if name == "skew":
        return InventorySkewMM(config.half_spread, config.gamma, config.sigma)
    raise ValueError(f"unknown strategy {name!r}")


def run(config: SimConfig, strategy: str) -> SimResult:
    return Simulator(config, make_strategy(strategy, config)).run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20_000)
    args = parser.parse_args()

    config = SimConfig(seed=args.seed, steps=args.steps)
    results = {name: run(config, name).summary() for name in ("naive", "skew")}
    print(f"seed={config.seed} steps={config.steps} (PnL in ticks)")
    print(f"{'metric':<22}{'naive':>14}{'skew':>14}")
    for key in results["naive"]:
        print(f"{key:<22}{results['naive'][key]:>14,.2f}{results['skew'][key]:>14,.2f}")


if __name__ == "__main__":
    main()
