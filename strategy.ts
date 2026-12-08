// Tail Rider — a two-leg paper-trading bot for the Pump.fun 6H Paper Bot Sprint
// (make.fun, agent-fun/replay/v2, ranked by net PnL on 10 SOL paper money).
//
// What the dev window actually shows (measured on the kit dataset, 1,222 sampled coins,
// 24h 2-3 Nov 2026; backtests below are means over 4 fail keys, four 6h slices):
//  - A bonding-curve price can never fall below its create price: sells can only undo buys,
//    so the virtual reserves return to their starting values. The floor is the create price.
//  - The pump is over in ~2 slots: by the time a buy fills (2-slot latency) the median coin
//    is already at 1.36-1.44x its create price, so chasing the launch loses. The house
//    momentum pilot loses -9.6 SOL, reversion -3.9 SOL, sniper -0.48 SOL on the same window.
//  - The least-bad early trade is a tiny scalp: buy young (age <= 3 slots), near the floor
//    (multiple <= 1.2x), on clean launches (creator buy 0-0.5 SOL, creator never sold), stake
//    0.01 SOL, sell the whole position at +15% / -12% / 10 slots. That leg alone is about
//    -0.008 SOL per 6h slice — the fee drag (~4.6% per round trip) is most of the loss.
//  - The upside lives in the deep runners: coins that reach real SOL 50 complete (migrate)
//    62.5% of the time, and completion pays ~14.7x the create price. The deep leg buys one
//    0.5 SOL stake (the 1% cap at real 50) on a runner at least 10 slots old — old enough to
//    be organic, not a bundled launch — and rides it with a wide trailing stop (arm +50%,
//    trail -30%) until the harness closes it on completion or the flatten. On its own the
//    deep leg is a lottery ticket (2 of 4 slices positive, best +0.50 SOL); with the bread
//    leg it is the only part of the bot that can plausibly beat holding cash.
//  - The guardrail needs >= 20 coins with >= 0.01 SOL round trips. The bread leg alone
//    reaches only 13-17 such coins per 6h slice, so a filler (tier B) tops the count up
//    to 25 qualifying buys with the same early entry minus the 0.5 SOL creator-buy cap.
//  - One trip per coin, ever: after a full exit the coin is marked done, because re-buying
//    a dumped launch only repeats the loss (this bug alone cost -8.6 SOL on the naive
//    buy-everything variant). No clock, no randomness, no I/O: the bot is a pure function
//    of the batches the harness sends, so the two grader runs agree byte for byte.
//
// Pure function of the batches the harness sends: no clock, no randomness, no I/O, iteration
// only over insertion-ordered maps. Deterministic by construction.

import type { Batch, Bot, BotState, OrderInput, Pubkey } from './vendor/makefun-bot.ts';

export interface Params {
  /** Youngest age (slots since CreateEvent) at which a first buy may be decided. 0 = any age. */
  minAge: number;
  /** Oldest age (slots since CreateEvent) at which a first buy may still be decided. */
  maxAge: number;
  /** Real SOL reserve needed before a first buy (a 0.01 SOL buy needs real >= 1 SOL at the 1% cap). */
  minRqSol: number;
  /** Entry multiple (price now / create price) window: skip coins that already ran too far. */
  minEntryMult: number;
  maxEntryMult: number;
  /** Creator's own buys in the create slot: skip launches the creator loaded above this (SOL). */
  maxDevBuySol: number;
  /** ...and skip launches with no creator buy at all below this (SOL). 0 = no minimum. */
  minDevBuySol: number;
  /** Skip the coin when the creator sold in its first slots. */
  skipDevSold: boolean;
  /** SOL to put into one coin in total. */
  stakeSol: number;
  /** Smallest single buy worth paying the tx fee for (SOL). */
  minBuySol: number;
  /** Slippage allowed on buys (bps). */
  buySlipBps: number;
  /** First take-profit: sell this share of the position once it is worth this much over cost. */
  tp1Gain: number;
  tp1Part: number;
  /** Trailing stop: once up at least trailArm, exit on a fall of trail from the best value. */
  trailArm: number;
  trail: number;
  /** Exit when the position is worth this much under its cost. */
  stopLoss: number;
  /** Exit after holding this many slots regardless. */
  maxHold: number;
  /** Exit when no trade has hit the coin for this many slots. */
  staleSlots: number;
  /** Most positions open at once. */
  maxOpen: number;
  /** Most SOL at cost across all positions at once (a drawdown guard). */
  maxExposureSol: number;
  /** Allow adding to a position after the first buy. */
  pyramid: boolean;
  /** Total SOL a position may grow to while pyramiding (first buy is stakeSol). */
  maxStakeSol: number;
  /** Adds only while the entry multiple is at most this (never chase the top). */
  addMaxMult: number;
  /** Adds only while the entry multiple is at least this (pyramid a running leg). 0 = no floor. */
  addMinMult: number;
  /** Adds only within this many slots after the coin was created. */
  addWindow: number;
  /** Pullback entry: only buy when the price has fallen this much (bps) from its peak. 0 = off. */
  pullbackBps: number;
  /** Minimum peak multiple for a pullback entry (the coin must have run up first). */
  minPeakMult: number;
  /** Guardrail filler: while fewer than this many coins have been bought, also buy
      coins that fail the dev filters (tier B), so the 20-coin minimum bar is met. 0 = off. */
  fillerTarget: number;
  /** Smallest single buy for a tier-B filler coin (every filler buy must clear the 0.01 SOL bar). */
  fillerMinBuySol: number;
  /** Tier-B filler still caps the creator's create-slot buy at this (SOL) and still
      skips a creator who sold early — only the 0.5 SOL tier-A cap is relaxed. */
  fillerMaxDevBuySol: number;
  /** Deep leg (completion hunter): buy a proven runner once real SOL reaches this.
      0 = deep leg off. Uses deepStakeSol, rides with the deep trailing stop. */
  deepRqSol: number;
  /** First-buy size for the deep leg (SOL) — the 1% cap still binds per order. */
  deepStakeSol: number;
  /** Deep leg only buys coins at least this old (slots) — skips bundled launches. */
  deepMinAge: number;
  /** Deep trailing stop: arm / trail (fractions of cost / peak value). */
  deepTrailArm: number;
  deepTrail: number;
  /** Deep leg exits when no trade has hit the coin for this many slots. */
  deepStaleSlots: number;
}

export const DEFAULT_PARAMS: Params = {
  // Bread leg: tiny early scalp (see header for the backtests behind each number).
  minAge: 0,
  maxAge: 3,
  minRqSol: 0.3,
  minEntryMult: 1.0,
  maxEntryMult: 1.2,
  maxDevBuySol: 0.5,
  minDevBuySol: 0,
  skipDevSold: true,
  stakeSol: 0.01,
  minBuySol: 0.003,
  buySlipBps: 10_000,
  tp1Gain: 0.15,
  tp1Part: 1.0,
  trailArm: 0.5,
  trail: 0.25,
  stopLoss: 0.12,
  maxHold: 10,
  staleSlots: 5_000,
  maxOpen: 5,
  maxExposureSol: 10,
  pyramid: true,
  maxStakeSol: 0.01,
  addMaxMult: 1.2,
  addMinMult: 0,
  addWindow: 5,
  pullbackBps: 0,
  minPeakMult: 1.0,
  fillerTarget: 25,
  fillerMinBuySol: 0.01,
  fillerMaxDevBuySol: 2.5,
  // Deep leg: completion hunter on proven runners.
  deepRqSol: 50,
  deepStakeSol: 0.5,
  deepMinAge: 10,
  deepTrailArm: 0.5,
  deepTrail: 0.3,
  deepStaleSlots: 2000,
};

const LAMPORTS = 1e9;
const CURVE_FEE = 0.0125;

interface Coin {
  created: number;
  creator: Pubkey;
  /** Create price (virtual SOL per virtual token). */
  p0: number;
  devBuy: number;
  devSold: boolean;
  /** Last slot with a trade. */
  lastTrade: number;
  /** Highest value multiple seen (price / p0). */
  peakMult: number;
  /** Never buy it again (exited, filtered out, or completed). */
  done: boolean;
}

interface Held {
  opened: number;
  /** 'bread' = small early scalp; 'deep' = completion hunter (different exit). */
  kind: 'bread' | 'deep';
  /** Entry multiple (price / create price) at the first buy. */
  entryMult: number;
  /** SOL sent in buys for this position (fees included). */
  invested: number;
  /** Best close value seen (SOL, curve + tx fees deducted). */
  peakValue: number;
  tookTp1: boolean;
  /** Close value at the latest batch. */
  lastValue: number;
}

export function createStrategy(p: Params = DEFAULT_PARAMS): Bot {
  const coins = new Map<Pubkey, Coin>();
  const held = new Map<Pubkey, Held>();
  /** Guardrail-qualifying first buys so far (buy >= the 0.01 SOL bar) — drives the filler gate. */
  let bought = 0;

  const coinOf = (mint: Pubkey, slot: number): Coin => {
    let c = coins.get(mint);
    if (c === undefined) {
      c = { created: slot, creator: '', p0: 0, devBuy: 0, devSold: false, lastTrade: slot, peakMult: 1, done: false };
      coins.set(mint, c);
    }
    return c;
  };

  /** What selling `tokens` would pay now, curve fees and one tx fee deducted (SOL). */
  const sellValue = (state: BotState, mint: Pubkey, tokens: bigint): number => {
    const curve = state.curves.get(mint);
    if (curve === undefined) return 0;
    const vq = Number(curve.virtual_quote_reserves);
    const vt = Number(curve.virtual_token_reserves);
    const t = Number(tokens);
    if (vt + t === 0) return 0;
    const q = (t * vq) / (vt + t);
    return (q / LAMPORTS) * (1 - CURVE_FEE) - Number(state.txFeeLamports()) / LAMPORTS;
  };

  return {
    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const now = batch.slot;
      const traded = new Set<Pubkey>();
      for (const e of batch.events) {
        if (e.event === 'CreateEvent') {
          const c = coinOf(e.mint, e.slot);
          c.created = e.slot;
          c.creator = e.creator;
          c.p0 = Number(e.virtual_quote_reserves) / Number(e.virtual_token_reserves);
        } else if (e.event === 'TradeEvent') {
          const c = coinOf(e.mint, e.slot);
          const sol = Number(e.sol_amount) / LAMPORTS;
          c.lastTrade = e.slot;
          const price = Number(e.virtual_quote_reserves) / Number(e.virtual_token_reserves);
          if (c.p0 > 0) {
            const mult = price / c.p0;
            if (mult > c.peakMult) c.peakMult = mult;
          }
          if (e.is_buy) {
            if (e.user === c.creator && e.slot === c.created) c.devBuy += sol;
          } else if (e.user === c.creator && e.slot - c.created <= p.maxAge) {
            c.devSold = true;
          }
          traded.add(e.mint);
        } else {
          const c = coinOf(e.mint, e.slot);
          c.done = true;
        }
      }

      const orders: OrderInput[] = [];
      const cap = state.hello.caps.max_orders_per_batch;
      const tx = Number(state.txFeeLamports()) / LAMPORTS;
      const pendingByMint = new Map<Pubkey, number>();
      for (const po of state.pending.values()) pendingByMint.set(po.order.mint, (pendingByMint.get(po.order.mint) ?? 0) + 1);

      // 1. Exits first: partial take-profit, trailing stop, hard stop, stale, max hold.
      for (const [mint, h] of held) {
        const pos = state.positions.get(mint);
        const curve = state.curves.get(mint);
        if (pos === undefined) {
          if (!pendingByMint.has(mint)) held.delete(mint);
          continue;
        }
        if (curve === undefined || curve.complete) continue;
        const value = sellValue(state, mint, pos.token_amount);
        const cost = Number(pos.cost_lamports) / LAMPORTS;
        if (value > h.peakValue) h.peakValue = value;
        h.lastValue = value;
        const c = coins.get(mint);
        const stale = c !== undefined && now - c.lastTrade >= p.staleSlots;
        const tooOld = now - h.opened >= p.maxHold;
        if (pendingByMint.has(mint)) continue;
        if (orders.length >= cap) break;
        // Deep leg: no take-profit, no hard stop, no max hold — ride the runner with
        // a wide trailing stop (or the harness closes it on completion / flatten).
        if (h.kind === 'deep') {
          let exit = false;
          if (h.peakValue >= cost * (1 + p.deepTrailArm) && value <= h.peakValue * (1 - p.deepTrail)) exit = true;
          if (!exit && c !== undefined && now - c.lastTrade >= p.deepStaleSlots && value < cost * (1 + p.deepTrailArm)) exit = true;
          if (!exit) continue;
          if (c !== undefined) c.done = true;
          orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
          continue;
        }
        // Partial take-profit: once, at +tp1Gain, sell tp1Part of the tokens.
        // A full-size TP1 sell ends the coin (one trip per coin — never re-buy a dumped launch).
        if (!h.tookTp1 && cost > 0 && value >= cost * (1 + p.tp1Gain)) {
          const part = (pos.token_amount * BigInt(Math.round(p.tp1Part * 1000))) / 1000n;
          if (part > 0n) {
            const full = part >= pos.token_amount;
            orders.push({ side: 'sell', mint, token_amount: full ? pos.token_amount : part, max_slippage_bps: 10_000 });
            h.tookTp1 = true;
            if (full && c !== undefined) c.done = true;
            continue;
          }
        }
        let exit = false;
        if (cost > 0 && value <= cost * (1 - p.stopLoss)) exit = true;
        if (!exit && h.peakValue >= cost * (1 + p.trailArm) && value <= h.peakValue * (1 - p.trail)) exit = true;
        // A stale coin is dead weight — but never dump a runner on staleness alone.
        if (!exit && stale && value < cost * (1 + p.trailArm)) exit = true;
        if (!exit && tooOld) exit = true;
        if (!exit) continue;
        // Full exit ends the coin (one trip per coin — never re-buy a dumped launch).
        if (c !== undefined) c.done = true;
        orders.push({ side: 'sell', mint, token_amount: pos.token_amount, max_slippage_bps: 10_000 });
      }

      // 2. Entries and adds on coins that traded this batch.
      let free = Number(state.freeCashLamports()) / LAMPORTS;
      let slotsLeft = p.maxOpen - state.committedPositionCount();
      let exposure = 0;
      for (const [mint, h] of held) exposure += h.invested;
      for (const mint of traded) {
        if (orders.length >= cap) break;
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        if (pendingByMint.has(mint)) continue;
        const c = coins.get(mint);
        if (c === undefined || c.done || c.p0 <= 0) continue;
        const h = held.get(mint);
        const price = Number(curve.virtual_quote_reserves) / Number(curve.virtual_token_reserves);
        const mult = price / c.p0;
        const rqSol = Number(curve.real_quote_reserves) / LAMPORTS;
        if (h === undefined) {
          // Deep leg first: a proven runner (real SOL deep, old enough to be organic).
          // It bypasses the bread filters entirely — different entry, different exit.
          if (p.deepRqSol > 0 && rqSol >= p.deepRqSol && now - c.created >= p.deepMinAge) {
            if (slotsLeft > 0) {
              const capSol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
              let amount = Math.min(capSol, p.deepStakeSol, p.maxExposureSol - exposure);
              if (amount > free - tx) amount = free - tx;
              if (amount >= p.minBuySol) {
                const lamports = BigInt(Math.floor(amount * LAMPORTS));
                orders.push({ side: 'buy', mint, quote_lamports: lamports, max_slippage_bps: p.buySlipBps });
                free -= amount + tx;
                exposure += amount;
                if (amount >= p.fillerMinBuySol) bought++;
                held.set(mint, { opened: now, kind: 'deep', entryMult: mult, invested: amount, peakValue: 0, tookTp1: false, lastValue: 0 });
                slotsLeft--;
              }
            }
            continue;
          }
          // First buy: young, strong, clean launch with room to buy.
          if (slotsLeft <= 0) continue;
          if (now - c.created < p.minAge) continue;
          // When the deep leg is on, never mark a coin done here: it may still become
          // a deep runner later (marking done at age 4 starved the deep leg entirely).
          const mayGoDeep = p.deepRqSol > 0;
          if (now - c.created > p.maxAge) { if (!mayGoDeep) c.done = true; continue; }
          if (rqSol < p.minRqSol) continue;
          if (mult < p.minEntryMult || mult > p.maxEntryMult) continue;
          // Pullback entry: only buy a runner that has dipped from its peak.
          if (p.pullbackBps > 0) {
            if (c.peakMult < p.minPeakMult) continue;
            if (mult > c.peakMult * (1 - p.pullbackBps / 10_000)) continue;
          }
          // Tier A: a clean launch (small creator buy, no creator selling).
          // Tier B (guardrail filler): the same entry with the creator-buy cap relaxed
          // to fillerMaxDevBuySol, bought only while few qualifying coins have been
          // bought at all, and never below the 0.01 SOL bar.
          const tierA = c.devBuy <= p.maxDevBuySol && c.devBuy >= p.minDevBuySol && (!p.skipDevSold || !c.devSold);
          const tierB = c.devBuy <= p.fillerMaxDevBuySol && c.devBuy >= p.minDevBuySol && (!p.skipDevSold || !c.devSold);
          let minBuy = p.minBuySol;
          if (!tierA) {
            if (!tierB || p.fillerTarget <= 0 || bought >= p.fillerTarget) { if (!mayGoDeep) c.done = true; continue; }
            minBuy = p.fillerMinBuySol;
          }
          const capSol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
          let amount = Math.min(capSol, p.stakeSol, p.maxExposureSol - exposure);
          if (amount > free - tx) amount = free - tx;
          if (amount < minBuy) continue;
          const lamports = BigInt(Math.floor(amount * LAMPORTS));
          orders.push({ side: 'buy', mint, quote_lamports: lamports, max_slippage_bps: p.buySlipBps });
          free -= amount + tx;
          exposure += amount;
          if (amount >= p.fillerMinBuySol) bought++;
          held.set(mint, { opened: now, kind: 'bread', entryMult: mult, invested: amount, peakValue: 0, tookTp1: false, lastValue: 0 });
          slotsLeft--;
        } else {
          // Deep positions never add (one buy, ride it out).
          if (h.kind === 'deep') continue;
          // Add while the coin keeps qualifying and the position is below its cap.
          // Two modes: top-up while still cheap (mult <= addMaxMult), or pyramid a
          // running leg (mult >= entryMult * addMinMult). Both may be set at once.
          if (!p.pyramid) continue;
          if (h.invested >= p.maxStakeSol - p.minBuySol) continue;
          if (now - c.created > p.addWindow) continue;
          if (mult < p.minEntryMult || mult > p.addMaxMult) continue;
          if (p.addMinMult > 0 && mult < h.entryMult * p.addMinMult) continue;
          const capSol = Number(state.maxBuyLamports(mint)) / LAMPORTS;
          let amount = Math.min(capSol, p.maxStakeSol - h.invested, p.maxExposureSol - exposure);
          if (amount > free - tx) amount = free - tx;
          if (amount < p.minBuySol) continue;
          const lamports = BigInt(Math.floor(amount * LAMPORTS));
          orders.push({ side: 'buy', mint, quote_lamports: lamports, max_slippage_bps: p.buySlipBps });
          free -= amount + tx;
          exposure += amount;
          h.invested += amount;
        }
      }
      return orders;
    },
  };
}
