#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads every *.in file in MAKEFUN_INPUT_DIR (default /input) and writes the
matching *.out file in MAKEFUN_OUTPUT_DIR (default /output).

Input (one JSON object per file): {"timestamps": [...], "values": [...]}
  timestamps: strictly increasing elapsed days in [0, 3650]
  values: finite positive amplitudes, at most 1000000
Output (one JSON object): {"label": ..., "onset_time": ...}
  label: sustained_rise | step_stable | spike_recovery | no_change
         | insufficient_data
  onset_time: a finite number inside the input time range for a change,
  otherwise null.

Method (standard library only, deterministic):
  1. Separate low floor readings from active readings.  Inactive periods
     log a floor level far below the active baseline, so the sorted values
     show a wide multiplicative gap between the floor cluster and the
     rest; isolated readings far below their local level are glitches.
  2. Apply rules A/B on the active readings (fewer than 15, or a span
     under 14 days) -> insufficient_data.
  3. Track the baseline with a rolling 75th percentile of log values.
     That follows the upper operating level and ignores floor readings,
     cycles and isolated glitches.  The baseline level itself is the
     mode of a causal (trailing) rolling track over the first half:
     the level the series spends the most time at, which a short early
     transient or edge dilution cannot move, and which a later change
     cannot leak into.
  4. Look for an upward departure of at least 15% over the baseline
     that does not return near the baseline in the next 15 readings.
     A peak that returns to near the baseline is a spike; a level that
     stays up and keeps rising is a sustained rise; a level that stays
     up and flattens is a step.  A departure confined to the last few
     readings with too little follow-up is insufficient_data (rule C),
     while a lone glitch, a decaying restart transient, or a return to
     an earlier high regime is not a departure at all.
  5. Confirm the change (enough readings and span before and after
     onset).  The onset is the first raw reading above +15% with the
     smoothed level staying up just after it, checked against a local
     two-piece change-point fit around the departure (which wins when
     the level was already rising at its split, i.e. a ramp).
"""

import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# A level change is significant at +15% over the baseline.
SIG = 1.15
LOG_SIG = math.log(SIG)
# A spike peaks at least this far above the baseline ...
# ... and returns to at most this far above it.  Kept at 1.40 (not
# Quick's 1.20, nor a peak-aware cap): a 1.20 cap and a peak/return
# ratio rule both reject the dev set's genuine spike (return 1.34x,
# peak/return 1.59), which is indistinguishable by peak, return or
# ratio from an overshoot step settling at 1.25x.  The dev examples
# are the generator's ground truth, so the 1.40 cap stands; an
# overshoot step settling at 1.20-1.40x is read as a spike (known
# limitation, same as the pre-review code).
SPIKE_END = 1.40
SPIKE_PEAK = 1.40
# A low cluster counts as floor when its median is below this fraction
# of the rest of the values and the gap separating it is at least this
# wide (multiplicative).
FLOOR_RATIO = 0.15
FLOOR_GAP = 3.0
# A reading is low when below this fraction of its local level.
LOCAL_LOW = 0.20
# A low reading counts as a glitch (an active reading) when isolated and
# below this fraction of its local level.
GLITCH_RATIO = 0.05
EPS = 1e-9


def med(a):
    """Median of a non-empty list."""
    b = sorted(a)
    n = len(b)
    mid = n // 2
    if n % 2:
        return b[mid]
    return 0.5 * (b[mid - 1] + b[mid])


def quant(a, q):
    """Quantile of a list (linear interpolation)."""
    b = sorted(a)
    n = len(b)
    if n == 0:
        return float("nan")
    if n == 1:
        return b[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    f = pos - lo
    return b[lo] * (1.0 - f) + b[hi] * f


def mode_level(track, count):
    """Most common track level (log space) over the first `count` values.

    The baseline is the level the series spends the most time at.  A
    short early transient (a few high readings) or edge dilution (small
    windows at the start) cannot move the mode the way they move a
    median of the first few values.  Returns None when the mode is weak
    (its bin holds under 20% of the values: the track keeps moving).
    """
    vals = track[:count]
    if not vals:
        return None
    width = math.log(1.1)
    bins = {}
    for v in vals:
        k = round(v / width)
        bins[k] = bins.get(k, 0) + 1
    bk = max(bins, key=lambda k: bins[k])
    if bins[bk] < 0.2 * len(vals):
        return None
    inbin = [v for v in vals if round(v / width) == bk]
    return med(inbin)


def rolling_q75(y, half=4):
    """Rolling 75th percentile of y over a centred window of 2*half+1."""
    n = len(y)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(quant(y[lo:hi], 0.75))
    return out


def rolling_q75_causal(y, window=9):
    """Rolling 75th percentile of y over a trailing window of `window`.

    Only looks at the past: a change cannot leak backwards into the
    track before it happens, so the baseline mode below is not
    contaminated by a level the series reaches only later.
    """
    n = len(y)
    out = []
    for i in range(n):
        lo = max(0, i - window + 1)
        out.append(quant(y[lo : i + 1], 0.75))
    return out


def separate_low(ts, vs, loc_log):
    """Return (low, glitch): low[i] marks a floor reading, glitch[i] an
    isolated sensor glitch (a low reading that still counts as active).

    loc_log[i] is the log of the local level near reading i (a rolling
    75th percentile of log values over the neighbouring readings): a
    reading far below its local level is low, and one far below it in
    isolation is a glitch.
    """
    n = len(ts)
    low = [False] * n
    # 1. Global split: the widest multiplicative gap in the sorted values,
    #    separating a bottom cluster far below the rest.
    order = sorted(range(n), key=lambda i: vs[i])
    sval = [vs[i] for i in order]
    best_gap = 0.0
    best_k = -1
    med_all = med(sval)
    for k in range(n - 1):
        if sval[k] <= 0.0 or sval[k + 1] >= med_all:
            continue
        gap = math.log(sval[k + 1] / sval[k])
        if gap > best_gap:
            best_gap = gap
            best_k = k
    split_done = False
    if best_k >= 0 and best_gap > math.log(FLOOR_GAP):
        lo_med = med(sval[: best_k + 1])
        hi_med = med(sval[best_k + 1 :])
        if lo_med < FLOOR_RATIO * hi_med:
            for j in range(best_k + 1):
                low[order[j]] = True
            split_done = True
    # 1b. Mirrored pass: the gate above (upper element below the
    #     overall median) fails exactly when floor readings dominate
    #     (over half the readings), because the median is then itself
    #     a floor value and no gap's upper element clears it.  A long
    #     floor plateau then enters the active set and can be read as
    #     a step.  So, if the first pass did not split, try the
    #     mirror: gaps whose lower cluster's median is far below the
    #     upper cluster's median, taking the widest such gap, and
    #     requiring the upper cluster to hold a real share of readings.
    if not split_done and n >= 8:
        need_hi = max(4, int(0.05 * n))
        # Only the widest gaps can be a floor boundary; checking the
        # median condition for every k would sort a fresh list each
        # time (O(n^2 log n) on a 30k-reading series).  Rank the gaps
        # once, then test the median condition on the widest few.
        gaps = []
        for k in range(3, n - 4):
            if sval[k] <= 0.0 or sval[k + 1] <= sval[k]:
                continue
            if n - k - 1 < need_hi:
                continue
            gaps.append((math.log(sval[k + 1] / sval[k]), k))
        gaps.sort(reverse=True)
        m_gap = 0.0
        m_k = -1
        for gap, k in gaps[:20]:
            if med(sval[: k + 1]) < FLOOR_RATIO * med(sval[k + 1 :]):
                m_gap = gap
                m_k = k
                break
        if m_k >= 0 and m_gap > math.log(FLOOR_GAP):
            for j in range(m_k + 1):
                low[order[j]] = True
    # 2. Local test: a reading far below its local level is low too.
    for i in range(n):
        if not low[i] and vs[i] < LOCAL_LOW * math.exp(loc_log[i]):
            low[i] = True
    # 3. Glitches: isolated low readings far below the local level.
    glitch = [False] * n
    for i in range(n):
        if not low[i]:
            continue
        prev_act = i > 0 and not low[i - 1]
        next_act = i < n - 1 and not low[i + 1]
        if prev_act and next_act and vs[i] < GLITCH_RATIO * math.exp(loc_log[i]):
            glitch[i] = True
    return low, glitch


def two_piece_fit(t, y, lo_i, hi_i):
    """Best split k in [lo_i, hi_i): constant before, line after.

    Returns (sse, k, slope, pre_level).  Prefix sums make each split O(1).
    """
    m = len(t)
    # Prefix sums.
    pt = [0.0] * (m + 1)
    ptt = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    pyy = [0.0] * (m + 1)
    for i in range(m):
        pt[i + 1] = pt[i] + t[i]
        ptt[i + 1] = ptt[i] + t[i] * t[i]
        py[i + 1] = py[i] + y[i]
        pty[i + 1] = pty[i] + t[i] * y[i]
        pyy[i + 1] = pyy[i] + y[i] * y[i]

    def sse_const(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        sy = py[b] - py[a]
        syy = pyy[b] - pyy[a]
        return syy - sy * sy / n

    def sse_line(a, b):
        n = b - a
        if n <= 1:
            return 0.0
        st = pt[b] - pt[a]
        stt = ptt[b] - ptt[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        syy = pyy[b] - pyy[a]
        den = n * stt - st * st
        if den <= 0.0:
            return sse_const(a, b)
        # SSE of the least-squares line.
        num = n * sty - st * sy
        return syy - (sy * sy) / n - num * num / (n * den)

    best = None
    for k in range(max(1, lo_i), min(m, hi_i) + 1):
        sse = sse_const(0, k) + sse_line(k, m)
        if best is None or sse < best[0]:
            # Post-segment slope (for the step/rise decision).
            n = m - k
            slope = 0.0
            if n > 1:
                st = pt[m] - pt[k]
                stt = ptt[m] - ptt[k]
                sy = py[m] - py[k]
                sty = pty[m] - pty[k]
                den = n * stt - st * st
                if den > 0.0:
                    slope = (n * sty - st * sy) / den
            pre = (py[k] - py[0]) / k if k > 0 else y[0]
            best = (sse, k, slope, pre)
    return best


def two_const_fit(t, y, lo_i, hi_i):
    """Best split k in [lo_i, hi_i): constant before, constant after."""
    m = len(t)
    py = [0.0] * (m + 1)
    pyy = [0.0] * (m + 1)
    for i in range(m):
        py[i + 1] = py[i] + y[i]
        pyy[i + 1] = pyy[i] + y[i] * y[i]

    def sse_const(a, b):
        n = b - a
        if n <= 0:
            return 0.0
        sy = py[b] - py[a]
        syy = pyy[b] - pyy[a]
        return syy - sy * sy / n

    best = None
    for k in range(max(1, lo_i), min(m, hi_i) + 1):
        sse = sse_const(0, k) + sse_const(k, m)
        if best is None or sse < best[0]:
            best = (sse, k)
    return best


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # Local levels (rolling 75th percentile of log values) for the
    # floor/glitch separation.  Reused below as the wide track.
    ay_all = [math.log(v) for v in vs]
    loc_log = rolling_q75(ay_all, half=7)
    low, glitch = separate_low(ts, vs, loc_log)
    act = [i for i in range(n) if not low[i]]
    if not act:
        return "insufficient_data", None
    # Active readings, and the full active set (glitches included) used
    # for rule C's time calculations.
    at = [ts[i] for i in act]
    ay = [math.log(vs[i]) for i in act]
    at_full = sorted([ts[i] for i in act] + [ts[i] for i in range(n) if glitch[i]])
    n_rule = len(act) + sum(1 for i in range(n) if glitch[i])
    # Rules A / B take precedence regardless of shape.
    if n_rule < 15:
        return "insufficient_data", None
    if at_full[-1] - at_full[0] < 14.0 - EPS:
        return "insufficient_data", None

    m = len(at)
    # Baseline track: rolling 75th percentile of log values.
    track = rolling_q75(ay)
    # Baseline level: the level the series spends the most time at in
    # the first half (the mode of a causal rolling track).  A short
    # early transient or edge dilution cannot move the mode.  The
    # track must be causal here: a centred track lets a level the
    # series reaches only later leak backwards, so an early change
    # makes the mode itself the new level and the change is missed.
    # Fall back to the median of the first values when the mode is
    # weak.
    track_wide = rolling_q75(ay, half=7)
    track_causal = rolling_q75_causal(ay, window=9)
    # Baseline level from the causal (trailing) track: a centred track
    # lets a later level leak backwards, so an early change makes the
    # mode itself the new level and the change is missed.
    base = mode_level(track_causal, max(3, m // 2))
    k0 = max(3, m // 7)
    if base is None:
        base = med(track[:k0])
    # Guard: if the series started at a much lower level than the
    # first-half mode (an early departure, e.g. a rise in two stages),
    # the baseline is the early level, not the mode.  The early level
    # is the median wide-track over readings 10-20, after the track
    # edge settles; a brief start-up transient cannot move it, and a
    # two-level mix sits within 8% of the settled upper level, well
    # above the 15% guard threshold.  The guard stays on the wide
    # track: on the causal track it fires spuriously when the early
    # active level sits slightly below the mode.  Also check the very
    # first readings: when the pre-step level holds only a few active
    # readings (a long floor period suppressed most of them), the
    # 10-20 window is already past the step, but the series still
    # started at the lower level.
    early = track_wide[10:20]
    if base is not None and len(early) >= 5:
        early_level = med(early)
        if early_level < base - math.log(1.15):
            base = early_level
    # Also check the very first readings: when the pre-change level
    # holds only a few active readings, the 10-20 window is already
    # past the change.  The median of the first readings is robust
    # to a brief start-up transient (a few high readings cannot move
    # it) and to isolated glitches (the causal track smooths them);
    # it only triggers when the series genuinely started lower.
    first = track_causal[:10]
    if base is not None and len(first) >= 5:
        first_level = med(first)
        post = track_causal[10:20]
        post_level = med(post) if len(post) >= 5 else None
        if (
            first_level < base - math.log(1.15)
            and post_level is not None
            and post_level > first_level + math.log(1.30)
        ):
            base = first_level
    k0 = max(3, m // 7)
    if base is None:
        base = med(track[:k0])
    bend = med(track[-k0:])
    end_ratio = math.exp(bend - base)
    peak = max(track)
    peak_ratio = math.exp(peak - base)
    peak_i = track.index(peak)

    # First sustained departure: track above base + 15%, and the level
    # stays up -- over the next 60 readings at least three quarters
    # must sit above base x 1.10, and the track must not come back
    # down near the baseline for 3 readings in a row (a 60-reading
    # window spans several weekly cycles, so a cycle cannot hide its
    # return inside the window).  A brief overshoot or restart
    # transient returns too.  Near the end the forward check is
    # vacuous and the confirmation rules decide, but the recurrence
    # check below still runs there: it only needs the past.
    dep_i = None
    for i in range(m):
        if track[i] <= base + LOG_SIG:
            continue
        nxt = track[i + 5 : i + 65]
        if len(nxt) >= 5:
            if quant(nxt, 0.25) <= base + math.log(1.10):
                continue
            # The return check scans from the candidate itself, not
            # from i+5: a baseline run straddling the window start
            # (e.g. a cycle's weekday stretch near the series end)
            # must not be cut short by the skip.
            run = 0
            returned = False
            for v in track[i : i + 65]:
                run = run + 1 if v <= base + math.log(1.05) else 0
                if run >= 3:
                    returned = True
                    break
            if returned:
                continue
        # Recurrence: the level just after the candidate must be
        # new.  If that level was already reached and then
        # abandoned (a return to baseline) in the 60 readings
        # before the candidate, the candidate is a cycle's high
        # phase recurring, not a departure.  A genuine rise passes
        # through the level once and never returns to baseline, so
        # it is not rejected.  The first 10 readings are excluded:
        # a start-up transient lives there and must not veto a
        # genuine step.  Two post readings already pin the level
        # well enough for the +-10% band, so this runs even for a
        # candidate at the very end of the series.
        post = track[i : i + 20]
        if len(post) >= 2:
            lvl = med(post)
            lo = lvl - math.log(1.10)
            hi = lvl + math.log(1.10)
            reached = False
            run = 0
            recurring = False
            for v in track[max(10, i - 60) : i]:
                if lo <= v <= hi:
                    reached = True
                if v <= base + math.log(1.05):
                    run += 1
                    if run >= 3 and reached:
                        recurring = True
                        break
                else:
                    run = 0
            if recurring:
                continue
        dep_i = i
        break
    if dep_i is None and end_ratio < SIG and peak_ratio < SIG:
        return "no_change", None

    # --- Spike test: an elevated run that returns to near baseline. ---
    # Elevated run: track above base + log(1.30).
    thr = base + math.log(1.30)
    runs = []
    i = 0
    while i < m:
        if track[i] > thr:
            j = i
            peak_so_far = track[i]
            while j < m and track[j] > base + math.log(1.15):
                # A run does not span a long inactive gap: the readings
                # after the gap are a new regime (the recovery), not a
                # continuation of the elevation.
                if j > i and at[j] - at[j - 1] > 14.0:
                    break
                # The run also ends once the level has fallen 25%
                # below the run's peak: an elevation that recovers only
                # mostly (settling above base x 1.15) still ends, so
                # it can be recognised as a spike instead of running
                # on to the end of the series.
                if track[j] < peak_so_far - math.log(1.25):
                    break
                peak_so_far = max(peak_so_far, track[j])
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    for (a, b) in runs:
        if b - a < 2:
            continue
        span = at[b - 1] - at[a]
        if span < 2.0 - EPS:
            continue
        # A spike peaks at least 30% above the baseline: a run whose
        # peak is lower is just the upper operating level wobbling.
        # (Runs only start above base x 1.30, so this is a floor,
        # not a new gate.)  The brief puts no amplitude floor on a
        # spike, so a modest peak is accepted when the recovery is
        # near-full; a tall peak is accepted with a partial recovery.
        peak = max(track[a:b])
        if peak <= base + math.log(1.30):
            continue
        modest_peak = peak < base + math.log(SPIKE_PEAK)
        # Decaying within itself (a restart transient) is not a spike:
        # the second half of a SHORT run must stay elevated.  A slow
        # recovery is not a transient: a run spanning 4 days or more
        # has already shown a sustained elevation, so the decay check
        # does not apply to it.
        half = (a + b) // 2
        if span < 4.0 and half > a and med(track[half:b]) < med(track[a:half]) - math.log(1.25):
            continue
        # Return after the run: the level after the run must have
        # fallen back toward the baseline, both in absolute terms (at
        # most SPIKE_END above base) and relative to the run's peak
        # (at most 80% of it).  A persistent step chopped into runs by
        # noise fails the relative check: its level after a dip is the
        # same step level as during the run.  The return window is 40
        # readings so a slow recovery has room to finish before the
        # level is measured.
        after = track[b : b + 40]
        if len(after) < 5:
            continue
        if at[-1] - at[b] < 3.0 - EPS:
            continue
        ret = med(after)
        if ret > base + math.log(SPIKE_END):
            continue
        if ret > peak - math.log(1.25):
            continue
        # A modest peak (below base x 1.40) counts as a spike only
        # when the recovery is near-full (back within 12% of the
        # baseline); a tall peak may settle higher.
        if modest_peak and ret > base + math.log(1.12):
            continue
        # Recurrence: if the run's peak level comes back later and
        # stays there, this run is one high phase of a cycle, not a
        # spike.  A genuine spike's peak level does not recur (the
        # post-gap level sits well below it).  Look past the return
        # window for five consecutive readings within 10% of the peak.
        lo_p = peak - math.log(1.10)
        hi_p = peak + math.log(1.10)
        recur = False
        look = track[b + 40 : b + 140]
        run_p = 0
        for v in look:
            if lo_p <= v <= hi_p:
                run_p += 1
                if run_p >= 5:
                    recur = True
                    break
            else:
                run_p = 0
        if recur:
            continue
        onset = refine_onset_spike(at, ay, base, a)
        if onset is None:
            continue
        # Pre-onset readings counted the same way confirm() counts
        # them: on the full active set (glitches included).  Counting
        # them on the glitch-free set can drop a genuine spike when
        # the baseline before it holds a few glitches.
        pre = [t for t in at_full if t < onset - EPS]
        if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0 - EPS):
            # Too little baseline before the elevation: a start-up
            # transient, not a spike.  Keep scanning later runs.
            continue
        if not confirm(at, onset, at_full=at_full):
            return "insufficient_data", None
        return "spike_recovery", onset
    # No confirmed spike: fall through to the persistent branch below.

    # --- Persistent elevation at the end: step or sustained rise. ---
    if end_ratio >= SIG or peak_ratio >= SIG:
        if dep_i is None:
            # No sustained departure was found, yet the series ends
            # elevated.  If the end level was already reached and then
            # abandoned earlier (a cycle's high phase recurring), the
            # end elevation is not a departure.  A genuinely new end
            # level falls through to the confirmation below (rule C).
            lo = bend - math.log(1.10)
            hi = bend + math.log(1.10)
            reached = False
            run = 0
            recurring = False
            for v in track[10 : max(10, len(track) - k0)]:
                if lo <= v <= hi:
                    reached = True
                if v <= base + math.log(1.05):
                    run += 1
                    if run >= 3 and reached:
                        recurring = True
                        break
                else:
                    run = 0
            if recurring:
                return "no_change", None
        # Tail-only departure?  A departure confined to the last few
        # readings is handled by rule C / confirmation below.
        onset = refine_onset_rise(at, ay, dep_i, base, track)
        if onset is None:
            return "no_change", None
        # Rule C: a clear upward departure only at the very end, with
        # 2-5 elevated active readings and under 7 days from the
        # midpoint to the last active time.
        tail = tail_departure(at, ay, at_full, base, onset)
        if tail == "C":
            return "insufficient_data", None
        if tail == "transient":
            return "no_change", None
        if not confirm(at, onset, at_full=at_full):
            return "insufficient_data", None
        # Persistence: a step or a rise must still be elevated at the
        # end.  An elevation that fully recovered (a spike the spike
        # test missed, or a cycle's high phase) reaches here when its
        # peak or end ratio cleared SIG, but it is not a persistent
        # change.  If the median of the last third of the track is
        # back below base x 1.15, it did not persist.
        tail_n = max(3, len(track) // 3)
        if med(track[-tail_n:]) < base + LOG_SIG:
            return "no_change", None
        # Middle return: the level must stay elevated between the
        # onset and the end.  A cycle's high phase is elevated at the
        # end (it recurs) but returns to the baseline in the middle;
        # that is not a persistent change.  Five consecutive track
        # readings back at the baseline is a genuine return, not
        # noise (the track is a rolling 75th percentile).  Scan from
        # the detected departure, not from the onset: for a slow ramp
        # the fitted onset precedes the visible elevation by weeks,
        # and the track blips above +15% and back long before the
        # level really leaves the baseline.  Only the departure
        # scan's sustained elevation counts as "clearly elevated";
        # a return after that is genuine.  (The onset can only be
        # non-None when dep_i is not None, so dep_i is valid here.)
        elev_i = dep_i
        if elev_i is not None:
            low_run = 0
            for v in track[elev_i:]:
                if v <= base + math.log(1.05):
                    low_run += 1
                    if low_run >= 5:
                        return "no_change", None
                else:
                    low_run = 0
        # Step or rise: does the level keep growing after onset?
        # A rise that is slowing still rises: the late-half growth
        # need only clear 10%, not the full 15% confirmation
        # threshold.  A step's plateau is flat, so its fitted late
        # growth sits near 1.0 and stays a step.
        growth = post_growth(at, track, onset)
        if growth >= 1.10:
            return "sustained_rise", onset
        return "step_stable", onset

    return "no_change", None


def refine_onset_spike(at, ay, base, run_a):
    """Onset of a spike: midpoint between the last pre-run active reading
    and the first elevated one.  The smoothed track lags the true
    onset, especially for a moderate spike, so the onset is found
    from the raw readings: the first elevated reading near the run
    start (searching back up to 15 readings), requiring the next
    readings to stay elevated so a lone noisy reading does not
    start a spike."""
    thr = base + math.log(1.10)
    start = max(0, run_a - 15)
    first = None
    for i in range(start, len(at)):
        if ay[i] > thr:
            nxt = ay[i + 1 : i + 4]
            if nxt and sum(1 for v in nxt if v > thr) >= 2:
                first = i
                break
    if first is None or first == 0:
        return None
    return 0.5 * (at[first - 1] + at[first])


def refine_onset_rise(at, ay, dep_i, base, track):
    """Onset of a persistent rise/step: threshold crossing, checked
    against a local change-point fit.

    Two estimates.  The crossing: the first raw reading above base
    +15% (near the detected departure) with the smoothed level
    staying above +12% just after it; onset is the midpoint of the
    readings bracketing that reading.  The fit: a two-piece
    (constant, line) / (constant, constant) fit on the slice of
    readings around the departure.  They agree for abrupt changes.
    When the fit lands much earlier than the crossing but the level
    stayed at the baseline just after the fit split, the fit is
    fitting the gentle start of the rise and the crossing is the
    onset; when the level was already rising just after the fit
    split, the fit split is the onset (a ramp).
    """
    m = len(at)
    if m < 8 or dep_i is None:
        return None
    # --- Threshold crossing on the raw readings, near the departure. ---
    cross = None
    start = max(0, dep_i - 10)
    for i in range(start, m):
        if ay[i] > base + LOG_SIG:
            nxt = track[i + 1 : i + 3]
            if not nxt or min(nxt) > base + math.log(1.12):
                cross = 0.5 * (at[i - 1] + at[i]) if i > 0 else at[0]
                break
    # --- Local two-piece fit, now over the full pre-departure history. ---
    # (hi stays at Quick's verbatim dep_i + 9: extending it to dep_i + 30
    # was measured to move one dev example's knee 6 days early, outside
    # its tolerance, while gaining only one noisy synthetic ramp case.)
    lo = 0
    hi = min(m, dep_i + 9)
    fit = None
    fit_slope = None
    if hi - lo >= 13:
        st = at[lo:hi]
        sy = ay[lo:hi]
        n = len(st)
        best = two_piece_fit(st, sy, 6, n - 7)
        best2 = two_const_fit(st, sy, 6, n - 7)
        k = None
        if best2 is not None and (best is None or best2[0] < best[0]):
            k = best2[1]
            fit_slope = 0.0
        elif best is not None:
            k = best[1]
            fit_slope = best[2]
        if k is not None and 0 < k < n:
            fit = 0.5 * (st[k - 1] + st[k])
    if cross is None:
        return fit
    if fit is None:
        return cross
    if fit >= cross - 2.0:
        return fit
    # Consistency: a genuine ramp's fitted slope must be steep enough
    # to reach +15% by the crossing time: (cross - fit) * slope should
    # be about log(1.15).  A spurious early knee is far too shallow
    # for the crossing it supposedly produced, so discard it and fall
    # back to the crossing (the veto below then decides as before).
    if fit_slope and fit_slope > 0 and (cross - fit) * fit_slope < 0.07:
        fit = None
        return cross
    # A genuine ramp (fit_slope > 0) legitimately has not reached +10%
    # just a few days after its true start, so the fast-confirmation
    # veto below -- meant for an abrupt step -- must not apply to it
    # when the fitted slope is comparable to the real rise that
    # follows.  Gate (b): the fitted slope must be at least 0.35x the
    # measured post-departure slope (end level vs base over the
    # departure-to-end span).  A spurious early knee's slope is far
    # shallower than the real rise that follows (dev-1 0.28x, dev-4
    # 0.22x), so it falls through to the veto below, which rejects it.
    # The 0.5x threshold of the previous round was too strict: for a
    # long or two-stage rise the late average slope exceeds the correct
    # early local slope (genuine long ramps measure 0.38x-0.56x, the
    # lowest a two-stage 120-day ramp at 0.38x), so 0.5x discarded
    # correct early fits and fell back to the late crossing.  0.35x
    # separates the two groups on every measured case (false <= 0.28x,
    # genuine >= 0.38x); deleting gate (b) outright was measured to
    # regress the dev examples to 6/8 (dev-1, dev-4), so it stays.
    if fit_slope and fit_slope > 0:
        end_lvl = med(track[-5:]) if len(track) >= 5 else track[-1]
        dep_t = at[dep_i] if dep_i is not None else at[0]
        span_post = at[-1] - dep_t
        real_slope = (end_lvl - base) / span_post if span_post > 0 else 0.0
        if real_slope > 0 and fit_slope >= 0.35 * real_slope:
            return fit
    # The fit lands well before the crossing: did the level actually
    # leave the baseline just after the fit split?
    after = [ay[j] for j in range(m) if fit + 2.0 <= at[j] <= fit + 6.0]
    if not after:
        after = [ay[j] for j in range(m) if at[j] > fit][:3]
    if after and med(after) <= base + math.log(1.10):
        return cross
    return fit


def tail_departure(at, ay, at_full, base, onset):
    """Classify a departure that lives only at the very end.

    Returns "C" (rule C -> insufficient_data), "transient" (a decaying
    restart transient or a return to an earlier high regime -> not a
    departure), or None (a normal, confirmable change).
    """
    # Elevated readings at/after the onset.
    post = [i for i in range(len(at)) if at[i] >= onset - EPS]
    if not post:
        return None
    # Is the departure confined to the tail?  Count elevated readings
    # (above base + 15%) from the end backwards.  One noisy dip
    # (still above the baseline, below the threshold) inside the run
    # does not break it: rule C counts the departure, not the noise.
    thr = base + LOG_SIG
    dip_thr = base + math.log(1.08)
    tail_n = 0
    first_tail_i = None
    dips = 0
    i = len(at) - 1
    while i >= 0:
        if ay[i] > thr:
            tail_n += 1
            first_tail_i = i
            i -= 1
        elif tail_n > 0 and dips == 0 and ay[i] > dip_thr:
            dips += 1
            i -= 1
        else:
            break
    if tail_n == 0:
        return None
    # Only a tail departure (the elevation starts near the end and the
    # readings before it are at baseline) is a candidate for C.
    pre_tail = [j for j in range(len(at)) if at[j] < onset - EPS]
    if not pre_tail:
        return None
    if tail_n > 5:
        return None
    # The departure must actually be confined to the tail: the level
    # just before the tail start must be at the baseline.  A persistent
    # elevation whose last readings merely wobble around the threshold
    # (noise dips breaking the consecutive run) is not a tail
    # departure.
    before = [ay[j] for j in range(max(0, first_tail_i - 10), first_tail_i)]
    if before and med(before) > base + math.log(1.10):
        return None
    # Lone glitch: a single elevated reading.
    if tail_n == 1:
        return "transient"
    # Decaying transient: the tail falls back toward the baseline.
    # (tail_vals only holds readings above base + 15%, so its last
    # value can never fall to base + 10%: this branch is unreachable
    # in practice, but it is kept to match the reviewed version.)
    tail_vals = [ay[j] for j in range(first_tail_i, len(at)) if ay[j] > thr]
    if tail_vals[-1] <= base + math.log(1.10) and tail_vals[0] > base + LOG_SIG:
        return "transient"
    # Return to an earlier high regime: the tail level matches a level
    # the series held earlier (before the departure).
    tail_med = med(tail_vals)
    early = [ay[j] for j in range(len(at)) if at[j] < onset - EPS]
    if early and abs(med(early) - tail_med) < math.log(1.15):
        # Only when the earlier level was actually sustained high.
        if med(early) > base + LOG_SIG:
            return "transient"
    # Rule C time condition, using the full active timestamps (glitches
    # included) for both calculations.
    first_tail_t = at[first_tail_i]
    # Last pre-departure active timestamp (full set).
    pre_full = [t for t in at_full if t < first_tail_t - EPS]
    if not pre_full:
        return None
    mid = 0.5 * (pre_full[-1] + first_tail_t)
    if at_full[-1] - mid < 7.0 - EPS:
        return "C"
    return None


def post_growth(at, track, onset):
    """Growth of the level after onset: fitted line over the LAST HALF
    of the post-onset span.  A finite ramp to a plateau must read as a
    step, not a rise: the ramp itself is growth, but the level after
    it is flat.  A genuine rise is still rising at the end, so the
    later half still grows.  Falls back to the full post-onset fit
    when the later half is too short to fit."""
    idx = [i for i in range(len(at)) if at[i] >= onset - EPS]
    if len(idx) < 3:
        return 1.0
    t_end = at[idx[-1]]
    t_mid = onset + (t_end - onset) / 2.0
    late = [i for i in idx if at[i] >= t_mid]
    if len(late) >= 3 and at[late[-1]] - at[late[0]] >= 7.0 - EPS:
        idx = late
    xs = [at[i] for i in idx]
    ys = [track[i] for i in idx]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 1.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    span = xs[-1] - xs[0]
    return math.exp(slope * span)


def confirm(at, onset, at_full=None):
    """Confirmation requirements for a change.

    Counts and spans use the full active timestamps (glitches
    included): rule B keeps active glitches as timestamps."""
    ts = at_full if at_full is not None else at
    pre = [t for t in ts if t < onset - EPS]
    post = [t for t in ts if t >= onset - EPS]
    if len(pre) < 6 or len(post) < 7:
        return False
    if pre[-1] - pre[0] < 10.0 - EPS:
        return False
    if post[-1] - post[0] < 14.0 - EPS:
        return False
    if len(ts) < 15 or ts[-1] - ts[0] < 14.0 - EPS:
        return False
    return True


def classify_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    if len(ts) != len(vs) or len(ts) < 4:
        return "insufficient_data", None
    label, onset = classify(ts, vs)
    if label not in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = None
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[: -len(".in")]
        try:
            with open(os.path.join(in_dir, fn), "r", encoding="utf-8") as f:
                data = json.loads(f.read())
            label, onset = classify_case(data)
        except Exception:
            # One malformed input must not abort the whole run: emit
            # insufficient_data for that case and keep going.
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
