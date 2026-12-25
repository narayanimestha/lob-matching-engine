from __future__ import annotations

import itertools
import math

import pytest

from lob import LimitOrderBook, Order, OrderType, Side
from lob.market_maker import (
    InventorySkewMM,
    MarketMaker,
    NaiveSymmetricMM,
    Quote,
    QuoteManager,
)
from lob.sim import SimConfig, Simulator, make_strategy, run

STRATEGIES = ["naive", "skew"]


def manager(strategy: MarketMaker, mid: int = 101) -> QuoteManager:
    return QuoteManager(LimitOrderBook(), strategy, itertools.count(1), 5, mid)


def test_refresh_replaces_quotes():
    mm = manager(NaiveSymmetricMM(1))
    mm.refresh(0)
    old = list(mm.live)
    mm.refresh(0)
    assert len(mm.book) == 2
    assert not any(order_id in mm.book for order_id in old)


def test_new_quotes_crossing_old_ones_do_not_self_trade():
    mm = manager(InventorySkewMM(1, gamma=1.0, sigma=1.0))
    assert mm.refresh(0) == Quote(100, 102)
    # Short 10 moves the new bid to 110, far above our own old ask at 102.
    # refresh() raises if either new order trades on entry.
    assert mm.refresh(-10) == Quote(110, 112)
    assert mm.book.depth(Side.BID) == [(110, 5)]
    assert mm.book.depth(Side.ASK) == [(112, 5)]


def test_quotes_are_post_only():
    mm = manager(InventorySkewMM(1, gamma=1.0, sigma=1.0))
    mm.book.submit(Order(100, Side.ASK, OrderType.LIMIT, 1, 103))
    assert mm.refresh(-10).bid == 102
    assert mm.book.remaining(100) == 1


def test_skew_moves_quotes_against_inventory():
    mm = InventorySkewMM(3, gamma=0.5, sigma=2.0)
    flat, long, short = (mm.quote(1_000, q) for q in (0, 5, -5))
    assert long.bid < flat.bid < short.bid
    assert long.ask < flat.ask < short.ask


@pytest.mark.parametrize("half_spread", [0, 0.5, -1, math.nan])
def test_invalid_half_spread_rejected(half_spread):
    with pytest.raises(ValueError):
        NaiveSymmetricMM(half_spread)


class SelfTradeAudit(LimitOrderBook):
    """Records every trade so the test does not rely on the simulator's counter."""

    def __init__(self) -> None:
        super().__init__()
        self.trades = []

    def submit(self, order):
        result = super().submit(order)
        self.trades.extend(result.trades)
        self.check_invariants()
        return result


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_simulation_never_self_trades(strategy):
    config = SimConfig(seed=7, steps=1_000, gamma=0.2)
    simulator = Simulator(config, make_strategy(strategy, config))
    simulator.book = simulator.mm.book = audit = SelfTradeAudit()
    result = simulator.run()

    mm_ids = simulator.mm.all_ids
    assert any(t.maker_id in mm_ids for t in audit.trades)
    assert not any(t.taker_id in mm_ids for t in audit.trades)
    assert result.self_trades == 0


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_same_seed_is_deterministic(strategy):
    config = SimConfig(seed=3, steps=1_000)
    assert run(config, strategy) == run(config, strategy)


def test_strategies_share_the_same_fair_path():
    config = SimConfig(seed=3, steps=1_000)
    assert run(config, "naive").fair == run(config, "skew").fair


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_pnl_decomposes_exactly(strategy):
    config = SimConfig(seed=11, steps=2_000)
    simulator = Simulator(config, make_strategy(strategy, config))
    r = simulator.run()
    total = r.cash + r.final_inventory * simulator.fair
    assert total == r.fill_edge + r.inventory_pnl
