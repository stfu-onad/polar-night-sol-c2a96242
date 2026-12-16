// Polar Night SOL Hourly Sprint bot (agent-fun/bars-replay/v1).
//
// Paper trading only: on hello we learn the universe, every batch carries
// one hourly bar per symbol, and our orders fill at the next bar open.
//
// Strategy (deterministic, long only, no leverage, no clock/random):
// - First tradable batch: buy an equal basket worth 40% of equity so the
//   bot participates at once instead of waiting for history to build.
// - From bar 10, every 14 bars: score each symbol by volatility-adjusted
//   momentum over 6/12/24 bars, keep the top 3 scoring clearly positive,
//   size them by softmax, and scale total exposure (cap 90% of equity,
//   25% per symbol) with breadth = share of symbols scoring positive.
//   Nothing positive -> go to cash; in a broad decline cash beats holding.
// - Between rebalances a 7% trailing stop per symbol and a drawdown
//   brake (halve exposure below 90% of peak equity) limit damage.
// - Sell proceeds never fund buys in the same reply, so a rebalance that
//   needs the proceeds completes its buys on the following batch.
// - A late guard tops up tiny buys if fewer than 10 orders were issued,
//   keeping the entry clear of the 8-trade guardrail.

import { runBars, type OrderInput } from './vendor/makefun-bars.ts';

const MAX_SLIPPAGE_BPS = 1500;
const INITIAL_EXPOSURE = 0.4;
const MAX_EXPOSURE = 0.9;
const MAX_WEIGHT = 0.25;
const TOP_K = 3;
const SCORE_THRESHOLD = 0.04;
const FIRST_REBALANCE = 10;
const REBALANCE_EVERY = 14;
const TRAILING_STOP = 0.07;
const MIN_TRADE_FRACTION = 0.0025;
const DRIFT_BAND = 0.02;

const closes = new Map<string, number[]>();
const trailPeak = new Map<string, number>();
let tradable = -1;
let peakEquity = 0;
let ordersIssued = 0;
let pendingTarget: Map<string, number> | null = null;

function score(symbol: string): number | null {
  const hist = closes.get(symbol) ?? [];
  if (hist.length < 7) return null;
  let total = 0;
  for (const lookback of [6, 12, 24]) {
    if (hist.length > lookback) {
      const ret = hist[hist.length - 1] / hist[hist.length - 1 - lookback] - 1;
      total += ret / Math.sqrt(lookback);
    }
  }
  const rets: number[] = [];
  for (let i = hist.length - 6; i < hist.length; i++) {
    rets.push(Math.log(hist[i] / hist[i - 1]));
  }
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const vol = Math.sqrt(rets.reduce((a, r) => a + (r - mean) ** 2, 0) / rets.length);
  return total / (vol * 30 + 0.3);
}

type State = Parameters<Parameters<typeof runBars>[0]['onBatch']>[0];

function currentValues(state: State): Map<string, number> {
  const values = new Map<string, number>();
  for (const [symbol, holding] of state.positions) {
    values.set(symbol, Number(state.value(symbol, holding.qty)));
  }
  return values;
}

function ordersForTarget(
  state: State,
  target: Map<string, number>,
): { orders: OrderInput[]; needsCompletion: boolean } {
  const orders: OrderInput[] = [];
  const equity = Number(state.equity);
  const values = currentValues(state);
  const minTrade = Math.max(2_000_000, equity * MIN_TRADE_FRACTION);
  let cash = Number(state.cash);
  let needsCompletion = false;
  const symbols = [...new Set([...values.keys(), ...target.keys()])].sort();
  for (const symbol of symbols) {
    const cur = values.get(symbol) ?? 0;
    const tgt = (target.get(symbol) ?? 0) * equity;
    const holding = state.positions.get(symbol);
    if (holding && cur - tgt > minTrade && cur > 0) {
      const qty = (holding.qty * BigInt(Math.floor(((cur - tgt) / cur) * 1e6))) / 1_000_000n;
      if (qty > 0n) {
        orders.push({ side: 'sell', symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      }
    }
  }
  for (const symbol of [...target.keys()].sort()) {
    const cur = values.get(symbol) ?? 0;
    const want = (target.get(symbol) ?? 0) * equity - cur;
    if (want > minTrade) {
      const spend = Math.min(want, cash * 0.995);
      if (spend > minTrade) {
        orders.push({
          side: 'buy',
          symbol,
          notional_quote_units: BigInt(Math.floor(spend)),
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        cash -= spend;
      }
      if (spend < want - minTrade) needsCompletion = true;
    }
  }
  const capped = orders.slice(0, state.hello.caps.max_orders_per_bar);
  ordersIssued += capped.length;
  return { orders: capped, needsCompletion: needsCompletion || capped.length < orders.length };
}

function rebalanceTarget(state: State): Map<string, number> {
  const scores = new Map<string, number>();
  for (const { symbol } of state.hello.symbols) {
    const s = score(symbol);
    if (s !== null) scores.set(symbol, s);
  }
  if (scores.size === 0) return new Map();
  const ranked = [...scores.keys()].sort((a, b) => (scores.get(b) ?? 0) - (scores.get(a) ?? 0));
  const chosen = ranked.slice(0, TOP_K).filter((s) => (scores.get(s) ?? 0) > SCORE_THRESHOLD);
  if (chosen.length === 0) return new Map();
  const breadth = [...scores.values()].filter((v) => v > SCORE_THRESHOLD).length / scores.size;
  let exposure = MAX_EXPOSURE * Math.min(1, breadth);
  if (peakEquity > 0 && Number(state.equity) < peakEquity * 0.9) exposure *= 0.5;
  const weights = new Map(
    chosen.map((s) => [s, Math.exp(Math.max(-3, Math.min(3, (scores.get(s) ?? 0) * 2)))]),
  );
  const total = [...weights.values()].reduce((a, b) => a + b, 0);
  return new Map(chosen.map((s) => [s, Math.min(MAX_WEIGHT, (exposure * (weights.get(s) ?? 0)) / total)]));
}

await runBars({
  onBatch(state, batch) {
    for (const bar of batch.bars) {
      const hist = closes.get(bar.symbol) ?? [];
      hist.push(Number(bar.c));
      closes.set(bar.symbol, hist);
    }
    if (state.warmingUp) return [];
    tradable += 1;
    peakEquity = Math.max(peakEquity, Number(state.equity));
    for (const symbol of state.positions.keys()) {
      const close = state.close(symbol);
      if (close !== null) {
        trailPeak.set(symbol, Math.max(trailPeak.get(symbol) ?? 0, Number(close)));
      }
    }

    if (tradable === 0) {
      const symbols = state.hello.symbols
        .map((s) => s.symbol)
        .filter((symbol) => state.close(symbol) !== null);
      if (symbols.length === 0) {
        tradable = -1;
        return [];
      }
      const target = new Map(symbols.map((s) => [s, INITIAL_EXPOSURE / symbols.length]));
      return ordersForTarget(state, target).orders;
    }

    if (pendingTarget !== null) {
      const target = pendingTarget;
      pendingTarget = null;
      const { orders, needsCompletion } = ordersForTarget(state, target);
      if (needsCompletion) pendingTarget = target;
      return orders;
    }

    if (tradable >= FIRST_REBALANCE && (tradable - FIRST_REBALANCE) % REBALANCE_EVERY === 0) {
      const target = rebalanceTarget(state);
      const equity = Number(state.equity);
      const values = currentValues(state);
      let drift = 0;
      for (const symbol of new Set([...values.keys(), ...target.keys()])) {
        const cur = equity > 0 ? (values.get(symbol) ?? 0) / equity : 0;
        drift = Math.max(drift, Math.abs((target.get(symbol) ?? 0) - cur));
      }
      if (drift < DRIFT_BAND) return [];
      const { orders, needsCompletion } = ordersForTarget(state, target);
      if (needsCompletion) pendingTarget = target;
      for (const symbol of [...trailPeak.keys()]) {
        if ((target.get(symbol) ?? 0) === 0) trailPeak.delete(symbol);
      }
      for (const [symbol, weight] of target) {
        const close = state.close(symbol);
        if (weight > 0 && close !== null) trailPeak.set(symbol, Number(close));
      }
      return orders;
    }

    // Trailing stops between rebalances.
    const orders: OrderInput[] = [];
    for (const symbol of [...state.positions.keys()].sort()) {
      const holding = state.positions.get(symbol);
      const close = state.close(symbol);
      const peak = trailPeak.get(symbol);
      if (holding && close !== null && peak && Number(close) < peak * (1 - TRAILING_STOP)) {
        orders.push({ side: 'sell', symbol, qty: holding.qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
        trailPeak.delete(symbol);
      }
    }
    if (orders.length > 0) {
      ordersIssued += orders.length;
      return orders;
    }

    // Guardrail guard: never finish a short window under 8 trades.
    if (tradable >= 58 && ordersIssued < 10) {
      const equity = Number(state.equity);
      const values = currentValues(state);
      const tiny = Math.max(2_000_000, equity * 0.003);
      let cash = Number(state.cash);
      for (const { symbol } of state.hello.symbols) {
        if (ordersIssued + orders.length >= 10) break;
        const cur = equity > 0 ? (values.get(symbol) ?? 0) / equity : 0;
        if (state.close(symbol) !== null && cur < MAX_WEIGHT - 0.01 && cash > tiny) {
          orders.push({
            side: 'buy',
            symbol,
            notional_quote_units: BigInt(Math.floor(tiny)),
            max_slippage_bps: MAX_SLIPPAGE_BPS,
          });
          cash -= tiny;
        }
      }
      ordersIssued += orders.length;
      return orders;
    }
    return [];
  },
});
