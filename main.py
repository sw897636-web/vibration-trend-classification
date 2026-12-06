











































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


SIG = 1.15
LOG_SIG = math.log(SIG)









SPIKE_END = 1.40
SPIKE_PEAK = 1.40



FLOOR_RATIO = 0.15
FLOOR_GAP = 3.0

LOCAL_LOW = 0.20


GLITCH_RATIO = 0.05
EPS = 1e-9


def med(a):

    b = sorted(a)
    n = len(b)
    mid = n // 2
    if n % 2:
        return b[mid]
    return 0.5 * (b[mid - 1] + b[mid])


def quant(a, q):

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






    n = len(y)
    out = []
    for i in range(n):
        lo = max(0, i - window + 1)
        out.append(quant(y[lo : i + 1], 0.75))
    return out


def separate_low(ts, vs, loc_log):








    n = len(ts)
    low = [False] * n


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









    if not split_done and n >= 8:
        need_hi = max(4, int(0.05 * n))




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

    for i in range(n):
        if not low[i] and vs[i] < LOCAL_LOW * math.exp(loc_log[i]):
            low[i] = True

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




    m = len(t)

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

        num = n * sty - st * sy
        return syy - (sy * sy) / n - num * num / (n * den)

    best = None
    for k in range(max(1, lo_i), min(m, hi_i) + 1):
        sse = sse_const(0, k) + sse_line(k, m)
        if best is None or sse < best[0]:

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


    ay_all = [math.log(v) for v in vs]
    loc_log = rolling_q75(ay_all, half=7)
    low, glitch = separate_low(ts, vs, loc_log)
    act = [i for i in range(n) if not low[i]]
    if not act:
        return "insufficient_data", None


    at = [ts[i] for i in act]
    ay = [math.log(vs[i]) for i in act]
    at_full = sorted([ts[i] for i in act] + [ts[i] for i in range(n) if glitch[i]])
    n_rule = len(act) + sum(1 for i in range(n) if glitch[i])

    if n_rule < 15:
        return "insufficient_data", None
    if at_full[-1] - at_full[0] < 14.0 - EPS:
        return "insufficient_data", None

    m = len(at)

    track = rolling_q75(ay)








    track_wide = rolling_q75(ay, half=7)
    track_causal = rolling_q75_causal(ay, window=9)



    base = mode_level(track_causal, max(3, m // 2))
    k0 = max(3, m // 7)
    if base is None:
        base = med(track[:k0])













    early = track_wide[10:20]
    if base is not None and len(early) >= 5:
        early_level = med(early)
        if early_level < base - math.log(1.15):
            base = early_level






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










    dep_i = None
    for i in range(m):
        if track[i] <= base + LOG_SIG:
            continue
        nxt = track[i + 5 : i + 65]
        if len(nxt) >= 5:
            if quant(nxt, 0.25) <= base + math.log(1.10):
                continue




            run = 0
            returned = False
            for v in track[i : i + 65]:
                run = run + 1 if v <= base + math.log(1.05) else 0
                if run >= 3:
                    returned = True
                    break
            if returned:
                continue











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



    thr = base + math.log(1.30)
    runs = []
    i = 0
    while i < m:
        if track[i] > thr:
            j = i
            peak_so_far = track[i]
            while j < m and track[j] > base + math.log(1.15):



                if j > i and at[j] - at[j - 1] > 14.0:
                    break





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






        peak = max(track[a:b])
        if peak <= base + math.log(1.30):
            continue
        modest_peak = peak < base + math.log(SPIKE_PEAK)





        half = (a + b) // 2
        if span < 4.0 and half > a and med(track[half:b]) < med(track[a:half]) - math.log(1.25):
            continue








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



        if modest_peak and ret > base + math.log(1.12):
            continue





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




        pre = [t for t in at_full if t < onset - EPS]
        if len(pre) < 6 or (pre and pre[-1] - pre[0] < 10.0 - EPS):


            continue
        if not confirm(at, onset, at_full=at_full):
            return "insufficient_data", None
        return "spike_recovery", onset



    if end_ratio >= SIG or peak_ratio >= SIG:
        if dep_i is None:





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


        onset = refine_onset_rise(at, ay, dep_i, base, track)
        if onset is None:
            return "no_change", None



        tail = tail_departure(at, ay, at_full, base, onset)
        if tail == "C":
            return "insufficient_data", None
        if tail == "transient":
            return "no_change", None
        if not confirm(at, onset, at_full=at_full):
            return "insufficient_data", None






        tail_n = max(3, len(track) // 3)
        if med(track[-tail_n:]) < base + LOG_SIG:
            return "no_change", None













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





        growth = post_growth(at, track, onset)
        if growth >= 1.10:
            return "sustained_rise", onset
        return "step_stable", onset

    return "no_change", None


def refine_onset_spike(at, ay, base, run_a):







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


def sse_single_line(t, y):
    """SSE of the single best-fit line across the whole window (no knee).
    Used by refine_onset_rise's significance gate: a genuine onset knee
    must explain the window's data meaningfully better than one plain
    line does, regardless of how fast the series grows later.
    """
    n = len(t)
    if n <= 1:
        return 0.0
    mx = sum(t) / n
    my = sum(y) / n
    sxx = sum((x - mx) ** 2 for x in t)
    if sxx <= 0:
        return sum((v - my) ** 2 for v in y)
    sxy = sum((t[i] - mx) * (y[i] - my) for i in range(n))
    slope = sxy / sxx
    intercept = my - slope * mx
    return sum((y[i] - (intercept + slope * t[i])) ** 2 for i in range(n))


def refine_onset_rise(at, ay, dep_i, base, track):















    m = len(at)
    if m < 8 or dep_i is None:
        return None

    cross = None
    start = max(0, dep_i - 10)
    for i in range(start, m):
        if ay[i] > base + LOG_SIG:
            nxt = track[i + 1 : i + 3]
            if not nxt or min(nxt) > base + math.log(1.12):
                cross = 0.5 * (at[i - 1] + at[i]) if i > 0 else at[0]
                break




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
        fit_sse = None
        if best2 is not None and (best is None or best2[0] < best[0]):
            k = best2[1]
            fit_slope = 0.0
            fit_sse = best2[0]
        elif best is not None:
            k = best[1]
            fit_slope = best[2]
            fit_sse = best[0]
        if k is not None and 0 < k < n:
            fit = 0.5 * (st[k - 1] + st[k])
    if cross is None:
        return fit
    if fit is None:
        return cross
    if fit >= cross - 2.0:
        return fit





    if fit_slope and fit_slope > 0 and (cross - fit) * fit_slope < 0.07:
        fit = None
        return cross

















    if fit_slope and fit_slope > 0:
        st_sse = at[lo:hi]
        sy_sse = ay[lo:hi]
        sse_line = sse_single_line(st_sse, sy_sse)
        # 0.56 sits between the highest true-fit ratio seen (r2: 0.519)
        # and the lowest false-fit ratio seen (dev-4: 0.604).
        if sse_line <= 0 or fit_sse <= 0.56 * sse_line:
            return fit


    after = [ay[j] for j in range(m) if fit + 2.0 <= at[j] <= fit + 6.0]
    if not after:
        after = [ay[j] for j in range(m) if at[j] > fit][:3]
    if after and med(after) <= base + math.log(1.10):
        return cross
    return fit


def tail_departure(at, ay, at_full, base, onset):







    post = [i for i in range(len(at)) if at[i] >= onset - EPS]
    if not post:
        return None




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


    pre_tail = [j for j in range(len(at)) if at[j] < onset - EPS]
    if not pre_tail:
        return None
    if tail_n > 5:
        return None





    before = [ay[j] for j in range(max(0, first_tail_i - 10), first_tail_i)]
    if before and med(before) > base + math.log(1.10):
        return None

    if tail_n == 1:
        return "transient"




    tail_vals = [ay[j] for j in range(first_tail_i, len(at)) if ay[j] > thr]
    if tail_vals[-1] <= base + math.log(1.10) and tail_vals[0] > base + LOG_SIG:
        return "transient"


    tail_med = med(tail_vals)
    early = [ay[j] for j in range(len(at)) if at[j] < onset - EPS]
    if early and abs(med(early) - tail_med) < math.log(1.15):

        if med(early) > base + LOG_SIG:
            return "transient"


    first_tail_t = at[first_tail_i]

    pre_full = [t for t in at_full if t < first_tail_t - EPS]
    if not pre_full:
        return None
    mid = 0.5 * (pre_full[-1] + first_tail_t)
    if at_full[-1] - mid < 7.0 - EPS:
        return "C"
    return None


def post_growth(at, track, onset):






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


            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
