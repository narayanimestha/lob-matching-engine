# lob-matching-engine

A deterministic price-time priority limit order book and market-making simulator in Python 3.11+ by Narayani Mestha.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Reproduce

```bash
pytest
python -m lob.sim --seed 42
python benchmark.py --seed 42
python plot_results.py --seed 42 --seeds 20   # writes results/
```

## Layout

| Path | Contents |
|---|---|
| `lob/order.py` | Order and trade types, input validation |
| `lob/book.py` | Matching engine |
| `lob/market_maker.py` | Strategies and quote lifecycle |
| `lob/sim.py` | Event loop, agents, accounting |

## Design

- Prices are integer ticks. `mid_price` is a derived float and is never an
  order price.
- Each price level is an `OrderedDict`: FIFO matching, O(1) cancel by ID.
- Price keys are a sorted list with eager deletion, so there are no stale
  entries. Adding or removing a level costs O(levels) in the worst case.
- The event queue is a heap ordered by `(integer time, sequence number)`.

## Invariants (tested)

- The book is never crossed after a command.
- Resting quantities are positive; FIFO holds within a level.
- Per order, submitted = filled + cancelled + resting.
- Matching agrees trade for trade with a naive O(n) reference book.
- The market maker never trades with itself: it cancels before quoting and is
  post-only.
- PnL = fill edge + inventory revaluation, exactly, in integer ticks.

## Market model

- **Fair value:** integer random walk with jumps, hidden from the market maker.
- **Noise traders:** market orders, plus expiring limit orders placed around a
  lagged public price.
- **Informed traders:** IOC orders when the top of book is mispriced against
  fair value. The maker's quotes stay live for a whole step, so they get picked
  off.
- **Strategies:** same half spread and size. `InventorySkewMM` shifts its
  centre by `-q * gamma * sigma^2`.
- **Paired comparison:** separate seeded random streams give both strategies
  the same fair path and the same order arrivals.

## Metrics

PnL is in ticks, marked to fair value, with no fees. `spread_capture` is
measured against the mid at quote time; `fill_edge` against fair value at fill
time. The gap between them reflects the maker's mispricing when filled.

## Limitations

- No latency model, fees or hard inventory limit.
- Requoting every step gives up queue priority even when the price is unchanged.
- `sigma` is given to the strategy, not estimated; with constant `gamma` and
  `sigma` the skew is a single linear coefficient.
- Parameters are illustrative and not calibrated to any real market.
- Self-trade prevention lives in the maker's quote lifecycle, not the engine.

## Results

| Benchmark (100,000 orders) | Value |
| :--- | :--- |
| Machine / Python | Windows AMD64 / Python 3.12.10 |
| Throughput (orders/sec) | 373,863 (447,103 msgs/sec incl. cancels) |
| p50 latency (us) | 1.70 |
| p99 latency (us) | 8.40 |

| Simulation, mean +/- std over 20 seeds | Naive | Skew |
| :--- | :--- | :--- |
| Final PnL (ticks) | -19,976.2 +/- 83,352.3 | -18,104.5 +/- 4,667.7 |
| Max drawdown (ticks) | 97,909.4 +/- 64,744.2 | 19,181.9 +/- 4,420.3 |
| Mean absolute inventory | 221.7 +/- 99.4 | 10.9 +/- 0.4 |

![Seed 42 comparison of NaiveSymmetricMM vs InventorySkewMM](results/comparison.png)
