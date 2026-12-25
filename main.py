"""Graduation-band buyer for the pump.fun 6H Paper Sprint (agent-fun/replay/v2).

The replay's coins bleed after they launch: measured on the dev window, a coin
bought at creation keeps falling unless it graduates.  A curve that fills to the
completion threshold closes every open position at its final reserves, and the
dev window showed the graduation band is where the payoff lives: a curve whose
real SOL reserve stands between BAND_LO and BAND_HI completes often enough that
buying it and cutting the ones that stall is net positive.

So this bot only trades that band.  When a TradeEvent leaves a curve's real
quote reserve inside [BAND_LO, BAND_HI] the bot buys into it, up to STAKE
lamports, each order within the 1%-of-real-reserve cap the harness sets
(state.max_buy_lamports), adding on later batches while the curve stays in the
band.  A position is sold when its marked value reaches TP of its cost, when it
drops to the stop loss, or after MAX_HOLD slots without graduating.  A curve
that completes is closed by the replay itself.

A second, tiny leg keeps the guardrails: the run must round-trip at least 0.01
SOL on each of at least 20 coins, so while the count is short the bot sends a
PROBE_LAMPORTS buy on a liquid curve and sells it on the next batch.

Deterministic by construction: no clock, no randomness, no I/O; work happens
per event of the batch (never a scan of every curve) and iteration follows
insertion-ordered dicts fed by the batch stream.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402  (after the sys.path line: -P leaves the script directory off sys.path)

SOL = makefun_bot.LAMPORTS_PER_SOL
BPS = makefun_bot.BPS

#: Real SOL reserve band (lamports) in which a curve is worth buying.
BAND_LO = 35 * SOL
BAND_HI = 70 * SOL
#: Most lamports spent on one position across its buys.
STAKE_LAMPORTS = 1 * SOL
#: Buys per position, each decided on a later batch: one, as the band model was
#: measured with; adds only grew the losing positions.
MAX_ADDS = 1
#: Slots to wait after a buy before adding to the same position.
ADD_GAP = 4
#: Curve fees a sell pays (protocol 95 + creator 30 bps), in bps.
CURVE_FEE_BPS = 125
#: Smallest single buy worth sending (also the guardrail's round-trip floor).
MIN_BUY_LAMPORTS = 10_000_000
#: Exits, against the position's cost: take profit at 3x, stop out at -15%.
TP_BPS = 20_000
SL_BPS = 1_500
#: Slots a position may be held before it is sold.
MAX_HOLD = 300
#: Slippage the bot is willing to accept (bps) on its buys and sells.
BUY_SLIPPAGE_BPS = 5_000
SELL_SLIPPAGE_BPS = 10_000
#: Guardrail probes: buy this much on a liquid curve and sell it next batch.
PROBE_LAMPORTS = 12_000_000
PROBE_MIN_RQ = 2 * SOL
PROBE_TARGET = 26
PROBE_IN_FLIGHT = 1

#: Largest creator create-slot buy (lamports) a curve in the band may have:
#: launches whose creator took a big stake at create are the ones that dump.
MAX_DEV_BUY = 2_500_000_000

#: Open positions by mint: kind, lamports invested, buys, opened slot, last buy slot.
book = {}
#: Per mint: creator, its create slot, and the creator's buys in that slot.
creators = {}
create_slots = {}
dev_buys = {}
#: client_id -> (kind, mint) for every order this bot has sent.
sent = {}
#: Mints whose buy and sell both filled, the buy at least MIN_BUY_LAMPORTS.
trips = set()
#: Mints this bot already decided to buy for the main leg.
tried = set()
#: Mints this bot already probed.
probed = set()


def _value_lamports(tokens, vt, vq):
    """What selling `tokens` into the curve's reserves would return, curve fees deducted."""
    if tokens <= 0 or vt + tokens <= 0:
        return 0
    q = tokens * vq // (vt + tokens)
    return q - (q * CURVE_FEE_BPS + BPS - 1) // BPS


def on_batch(state, batch):
    now = batch["slot"]
    caps = state.hello["caps"]
    tx = state.tx_fee_lamports()

    # ---- folds: what the bot's own orders did since the last batch ----
    for f in batch["fills"]:
        cid = f["client_id"]
        mint = f["mint"]
        if cid.startswith("_"):
            # A harness close (complete, flatten, writeoff): the position is gone.
            book.pop(mint, None)
            continue
        info = sent.pop(cid, None)
        if info is None:
            continue
        kind = info[0]
        if f["status"] != "filled":
            continue
        if f["side"] == "buy":
            b = book.get(mint)
            if b is None:
                book[mint] = {
                    "kind": kind,
                    "invested": int(f["quote_lamports"]),
                    "buys": 1,
                    "opened": f["slot"],
                    "last_buy_slot": f["slot"],
                }
            else:
                b["invested"] += int(f["quote_lamports"])
                b["buys"] += 1
                b["last_buy_slot"] = f["slot"]
        else:
            b = book.pop(mint, None)
            if b is not None and b["invested"] >= MIN_BUY_LAMPORTS:
                trips.add(mint)

    marks = {}
    for mk in batch["marks"]:
        marks[mk["mint"]] = mk

    pending_sell = set()
    pending_buy = {}
    probe_pending = 0
    for p in state.pending.values():
        o = p.order
        if o["side"] == "sell":
            pending_sell.add(o["mint"])
        else:
            pending_buy[o["mint"]] = pending_buy.get(o["mint"], 0) + int(o["quote_lamports"])
            if sent.get(o["client_id"], ("", ""))[0] == "probe":
                probe_pending += 1

    slots = caps["max_open_positions"] - state.committed_position_count()
    free = state.free_cash_lamports()
    orders = []
    limit = caps["max_orders_per_batch"]

    # ---- exits: sells decided before any new buy ----
    for mint in list(book):
        if len(orders) >= limit:
            break
        b = book[mint]
        if mint in pending_sell:
            continue
        pos = state.positions.get(mint)
        if pos is None:
            continue
        curve = state.curves.get(mint)
        if curve is not None and curve.complete:
            continue
        mk = marks.get(mint)
        if mk is not None:
            vt = int(mk["virtual_token_reserves"])
            vq = int(mk["virtual_quote_reserves"])
        elif curve is not None:
            vt = curve.virtual_token_reserves
            vq = curve.virtual_quote_reserves
        else:
            continue
        tokens = pos.token_amount
        value = _value_lamports(tokens, vt, vq) - tx
        basis = pos.cost_lamports + tx * (b.get("buys", 1) + 1)
        sell = False
        if b["kind"] == "probe":
            sell = True
        elif value * BPS >= basis * (BPS + TP_BPS):
            sell = True
        elif value * BPS <= basis * (BPS - SL_BPS):
            sell = True
        elif now - b["opened"] >= MAX_HOLD:
            sell = True
        if not sell:
            continue
        cid = state.client_id()
        orders.append(
            {
                "side": "sell",
                "client_id": cid,
                "mint": mint,
                "token_amount": tokens,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            }
        )
        sent[cid] = (b["kind"], mint)

    # ---- entries: mints whose trades this batch put in the graduation band ----
    cands = {}
    probe_cand = None
    for e in batch["events"]:
        kind = e["event"]
        if kind == "CreateEvent":
            creators[e["mint"]] = e["creator"]
            create_slots[e["mint"]] = e["slot"]
            dev_buys[e["mint"]] = 0
            continue
        if kind != "TradeEvent":
            continue
        mint = e["mint"]
        if (
            e["is_buy"]
            and e["slot"] == create_slots.get(mint)
            and e["user"] == creators.get(mint)
        ):
            dev_buys[mint] = dev_buys.get(mint, 0) + int(e["sol_amount"])
        rq = int(e["real_quote_reserves"])
        if BAND_LO <= rq <= BAND_HI:
            cands[mint] = rq
        elif (
            probe_cand is None
            and rq >= PROBE_MIN_RQ
            and mint not in probed
            and mint not in book
            and mint not in tried
        ):
            probe_cand = mint

    for mint in cands:
        if len(orders) >= limit:
            break
        if mint in tried or mint in book or mint in pending_buy:
            continue
        if dev_buys.get(mint, 0) > MAX_DEV_BUY:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        cap = state.max_buy_lamports(mint)
        amount = cap if cap < STAKE_LAMPORTS else STAKE_LAMPORTS
        if amount < MIN_BUY_LAMPORTS:
            continue
        if slots <= 0 or free < amount + tx:
            continue
        cid = state.client_id()
        orders.append(
            {
                "side": "buy",
                "client_id": cid,
                "mint": mint,
                "quote_lamports": amount,
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            }
        )
        sent[cid] = ("main", mint)
        tried.add(mint)
        free -= amount + tx
        slots -= 1

    # ---- adds: more into a position while its curve stays in the band ----
    for mint in list(book):
        if len(orders) >= limit:
            break
        b = book[mint]
        if b["kind"] != "main" or b["buys"] >= MAX_ADDS:
            continue
        if now - b["last_buy_slot"] < ADD_GAP:
            continue
        if mint in pending_buy or mint in pending_sell:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if not (BAND_LO <= curve.real_quote_reserves <= BAND_HI):
            continue
        remaining = STAKE_LAMPORTS - b["invested"]
        cap = state.max_buy_lamports(mint)
        amount = remaining if remaining < cap else cap
        if amount < MIN_BUY_LAMPORTS or free < amount + tx:
            continue
        cid = state.client_id()
        orders.append(
            {
                "side": "buy",
                "client_id": cid,
                "mint": mint,
                "quote_lamports": amount,
                "max_slippage_bps": BUY_SLIPPAGE_BPS,
            }
        )
        sent[cid] = ("main", mint)
        free -= amount + tx

    # ---- probes: small round trips so the 20-coin guardrail is met ----
    if (
        probe_cand is not None
        and len(trips) + probe_pending < PROBE_TARGET
        and probe_pending < PROBE_IN_FLIGHT
        and slots > 0
        and len(orders) < limit
    ):
        cap = state.max_buy_lamports(probe_cand)
        amount = cap if cap < PROBE_LAMPORTS else PROBE_LAMPORTS
        if amount >= MIN_BUY_LAMPORTS and free >= amount + tx:
            cid = state.client_id()
            orders.append(
                {
                    "side": "buy",
                    "client_id": cid,
                    "mint": probe_cand,
                    "quote_lamports": amount,
                    "max_slippage_bps": BUY_SLIPPAGE_BPS,
                }
            )
            sent[cid] = ("probe", probe_cand)
            probed.add(probe_cand)

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
