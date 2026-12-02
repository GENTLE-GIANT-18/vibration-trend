"""Vibration trend classification and onset estimation (make.fun).

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...days...], "values": [...positive amplitudes...]}
Writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output):
{"label": <one of five>, "onset_time": <number|null>}

Method (all in log space, where changes are multiplicative):
  1. Split off low "floor" readings logged while the machine is inactive:
     the lowest large log-gap in the value distribution, guarded so a
     genuine low baseline is never discarded as floor.
  2. Rules A/B for insufficient_data (too few active readings / too short
     an active span), using the full active timestamps.
  3. Remove isolated glitches (a reading that disagrees with both its
     neighbours while the neighbours agree with each other) for fitting
     only; counts and spans keep the glitches.
  4. Robust 2-day bin medians of the fitted active readings.
  5. Change-point search on the bins (flat-before + step/line-after vs
     a single line = gradual drift), then a transition fit on the raw
     readings around the candidate to refine the onset.
  6. Confirm the change (pre/post counts and spans) and apply rule C
     for a short elevated tail; classify the post-onset shape as
     sustained_rise / step_stable / spike_recovery / no_change.
Only the Python standard library is used. Deterministic: no clock,
no randomness, no network.
"""

import json
import math
import os
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

LN14 = math.log(1.4)
LN5 = math.log(5.0)


def _med(xs):
    return median(xs)


def floor_split(t, v):
    """Return a boolean list: True for active readings.

    Floor readings form a tight low cluster separated from the active
    readings by a large multiplicative gap.  The split is taken at the
    lowest qualifying gap so a genuine low baseline is never mistaken
    for floor: a gap qualifies only when the lower cluster is really
    low in absolute terms and either interleaved in time with the
    active readings, or (when it all precedes them) the active part
    spans under 14 days or the ratio is extreme.
    """
    n = len(v)
    order = sorted(range(n), key=lambda i: v[i])
    sv = [v[i] for i in order]
    st = [t[i] for i in order]
    best = None
    for j in range(n - 1):
        if sv[j] <= 0.0 or sv[j + 1] <= 0.0:
            continue
        gap = math.log(sv[j + 1]) - math.log(sv[j])
        if gap < LN14:
            continue
        upper_n = n - 1 - j
        lower_n = j + 1
        if lower_n < 5 or upper_n < 1:
            continue
        lower = sv[:j + 1]
        upper = sv[j + 1:]
        lower_med = _med(lower)
        upper_med = _med(upper)
        # A floor cluster is really low in absolute terms; a genuine
        # low baseline that happens to be separated by a sampling gap
        # must never be discarded, so a low median alone is not enough.
        if lower_med > 0.3:
            continue
        # Is any lower-cluster reading after the first upper reading?
        first_upper_t = min(st[j + 1:])
        interleaved = any(x > first_upper_t for x in st[:j + 1])
        upper_span = max(st[j + 1:]) - first_upper_t
        if upper_n >= 8:
            if interleaved:
                if lower_med > 0.4 * upper_med:
                    continue
            else:
                if upper_span >= 14.0 and lower_med > 0.08 * upper_med:
                    continue
        else:
            # Few readings above the gap: this is exactly what rules
            # A and B look like (a mostly-inactive series), so the
            # split must be allowed -- but only when the lower cluster
            # is very low and the gap is wide, so a single glitch on
            # a low baseline cannot discard the whole baseline.
            if lower_med > 0.15 or gap < math.log(3.0):
                continue
            if not interleaved and upper_span >= 14.0:
                continue
        if best is None or gap > best[0]:
            best = (gap, sv[j])
    if best is not None:
        thr = best[1]
        return [x > thr for x in v]
    return [True] * n


def deglitch_mask(ta, ya):
    """Boolean mask of readings to use for fitting.

    A reading is dropped when it is a floor leftover (far below both
    neighbouring medians) or an isolated glitch (far from both
    neighbours while the neighbours agree with each other).  A genuine
    step is never dropped: across a step the two sides disagree, so
    the isolation test fails.
    """
    n = len(ta)
    keep = [True] * n
    for i in range(n):
        lo = max(0, i - 5)
        hi = min(n, i + 6)
        left = ya[lo:i]
        right = ya[i + 1:hi]
        lm = _med(left) if left else None
        rm = _med(right) if right else None
        if lm is not None and rm is not None:
            if abs(lm - rm) <= 0.35:
                mid = 0.5 * (lm + rm)
                if abs(ya[i] - mid) > 0.55:
                    # A glitch is isolated: both immediate neighbours
                    # sit at the local level.  A short spike is a
                    # run: at least one immediate neighbour is also
                    # clearly off in the same direction, so keep it.
                    # (For the first/last spike reading the neighbour
                    # on the spike side is elevated; for a middle
                    # reading both are.)
                    dev = ya[i] - mid
                    nbr = False
                    for j in (i - 1, i + 1):
                        if 0 <= j < n:
                            d = ya[j] - mid
                            if dev > 0 and d > 0.25:
                                nbr = True
                            if dev < 0 and d < -0.25:
                                nbr = True
                    if not nbr:
                        keep[i] = False
                        continue
            # floor leftover: far below both sides
            if ya[i] < lm - 1.0 and ya[i] < rm - 1.0:
                keep[i] = False
        elif lm is not None:
            if abs(ya[i] - lm) > 0.7:
                keep[i] = False
        elif rm is not None:
            if abs(ya[i] - rm) > 0.7:
                keep[i] = False
    return keep


def bin_medians(ta, ya, keep):
    """2-day (or wider for very long series) bin medians.

    Returns (bt, bl): bin centre times and median log-values.  The bin
    width adapts so there are at most ~120 bins.
    """
    span = ta[-1] - ta[0] if len(ta) > 1 else 0.0
    width = max(2.0, span / 120.0)
    t0 = ta[0]
    bins = {}
    for i in range(len(ta)):
        if not keep[i]:
            continue
        k = int((ta[i] - t0) // width)
        bins.setdefault(k, []).append((ta[i], ya[i]))
    bt, bl = [], []
    for k in sorted(bins):
        pts = bins[k]
        bt.append(_med([p[0] for p in pts]))
        bl.append(_med([p[1] for p in pts]))
    return bt, bl


def _prefix(xs):
    s1 = [0.0]
    s2 = [0.0]
    for x in xs:
        s1.append(s1[-1] + x)
        s2.append(s2[-1] + x * x)
    return s1, s2


def _seg_cost(s1, s2, a, b):
    """Sum of squared errors of xs[a:b] around their mean (0 if <2)."""
    m = b - a
    if m <= 0:
        return 0.0
    tot = s1[b] - s1[a]
    tot2 = s2[b] - s2[a]
    c = tot2 - tot * tot / m
    return c if c > 0.0 else 0.0


def _line_cost(bt, bl, a, b):
    """Least-squares line cost of bl[a:b] over bt[a:b]."""
    m = b - a
    if m < 3:
        return None
    st = sum(bt[a:b])
    sl = sum(bl[a:b])
    stt = sum(x * x for x in bt[a:b])
    stl = sum(bt[i] * bl[i] for i in range(a, b))
    den = m * stt - st * st
    if abs(den) < 1e-12:
        return None
    slope = (m * stl - st * sl) / den
    icept = (sl - slope * st) / m
    c = 0.0
    for i in range(a, b):
        r = bl[i] - (icept + slope * bt[i])
        c += r * r
    return c, slope, icept


def detect_departure(bt, bl):
    """Best single change point on the bin medians.

    Returns (split_index, pre_level, post_level, shift, model) or None.
    model is 'step' or 'line'.  The post model is a flat level or a
    rising line starting at the pre level; a single global line (drift)
    is compared so a gradual drift is not mistaken for a change.
    """
    m = len(bt)
    if m < 4:
        return None
    s1, s2 = _prefix(bl)
    total = _seg_cost(s1, s2, 0, m)
    if total <= 0.0:
        return None
    drift = _line_cost(bt, bl, 0, m)
    drift_cost = drift[0] if drift else total
    best = None
    for s in range(2, m - 1):
        pre = _med(bl[:s])
        post = _med(bl[s:])
        shift = post - pre
        if shift < 0.10:
            continue
        c_step = _seg_cost(s1, s2, 0, s) + _seg_cost(s1, s2, s, m)
        c = c_step
        model = "step"
        line = _line_cost(bt, bl, s, m)
        if line is not None:
            slope = line[1]
            if slope > 0.0:
                # line after the split, anchored loosely: use its cost
                c_line = _seg_cost(s1, s2, 0, s) + line[0]
                if c_line < c:
                    c = c_line
                    model = "line"
        gain = total - c
        if best is None or gain > best[0]:
            best = (gain, s, pre, post, shift, model, c)
    if best is None:
        return None
    gain, s, pre, post, shift, model, c = best
    if shift < 0.16:
        return None
    # significance: the change must explain a good share of the variance
    if gain < 0.30 * total:
        return None
    # gradual drift: a single line explains the data nearly as well
    if drift_cost <= 1.10 * c and shift < 0.30:
        return None
    return (s, pre, post, shift, model)


def locate_onset(bt, bl, ta, ya, keep):
    """First bin that leaves the local pre-change band.

    Scans bins from early to late.  At each bin the pre level is the
    median of the bins in the 25 days before it, and the threshold is
    the larger of 0.20 log and twice the pre window's detrended spread
    (median absolute deviation after removing a slow trend), so a
    recurring operating level that also appears in the pre window
    does not fire, while a genuine step, spike, or rise does.  It
    fires on either of two signatures, and in both cases at least
    three of the next six fitted readings must be clearly elevated
    (a lone glitch or a two-reading transient cannot do that; a
    genuine spike is multi-reading and multi-day by definition):
      (A) the median of the bins in the 10 days after the bin clears
          the threshold -- the step / gradual-rise signature, which
          a post-window median sees earlier than any single bin;
      (B) the bin itself clears the threshold by at least 0.35 log --
          the short-spike signature, which a post-window median
          dilutes away when the spike lasts only a few days and the
          window is mostly baseline.
    A local pre level is what keeps recurring operating levels from
    looking like a departure: the level has to leave the band it was
    just in.  Returns the firing bin time, or None.
    """
    m = len(bt)
    if m < 5:
        return None
    for s in range(2, m):
        tau = bt[s]
        pre = [bl[j] for j in range(s) if tau - bt[j] <= 25.0]
        if len(pre) < 4:
            continue
        if tau - bt[0] < 5.0:
            continue
        pre_level = _med(pre)
        # Spread of the pre window after removing any slow trend, so
        # a gradual rise inside the pre window does not inflate the
        # threshold and delay the firing; operating-level oscillation
        # (not a trend) still widens it.
        pre_ts = [bt[j] for j in range(s) if tau - bt[j] <= 25.0]
        mt = _med(pre_ts)
        my = _med(pre)
        num = sum((a - mt) * (b - my) for a, b in zip(pre_ts, pre))
        den = sum((a - mt) ** 2 for a in pre_ts)
        slope = num / den if den > 0 else 0.0
        resid = [b - (my + slope * (a - mt))
                 for a, b in zip(pre_ts, pre)]
        mad = _med([abs(x - _med(resid)) for x in resid])
        thr = min(0.45, max(0.20, 2.0 * mad))
        post = [bl[j] for j in range(s, m) if bt[j] - tau <= 10.0]
        if len(post) < 2:
            continue
        post_level = _med(post)
        if post_level - pre_level < thr and bl[s] - pre_level < 0.35:
            continue
        # Density-adaptive confirmation: among the next six fitted
        # readings at/after tau, at least three must be clearly
        # elevated.  A fixed 7-day window fails on sparse series
        # (under one reading a day).
        nxt = [i for i in range(len(ta))
               if keep[i] and ta[i] >= tau][:6]
        elev = [i for i in nxt if ya[i] > pre_level + 0.15]
        if len(elev) < 3:
            continue
        return tau
    return None


def rule_c_tail(ta, ya, keep):
    """Rule C: a clear upward departure only at the very end, with
    2 to 5 elevated active readings and a tail span under 7 days,
    is insufficient_data rather than a change.

    The tail is the fitted active readings in the last 7 days.  The
    pre level is the median of the fitted readings in the 20 days
    before the first elevated tail reading.  A lone glitch, a
    decaying transient, or a return to a level the series has held
    before does not count.
    Returns True when rule C applies.
    """
    fit = [(ta[i], ya[i]) for i in range(len(ta)) if keep[i]]
    if len(fit) < 10:
        return False
    last_t = fit[-1][0]
    tail = [(t, y) for t, y in fit if t > last_t - 7.0]
    if len(tail) < 2:
        return False
    # Pre level from the readings just before the tail window.
    pre = [y for t, y in fit if last_t - 27.0 <= t <= last_t - 7.0]
    if len(pre) < 5:
        pre = [y for t, y in fit if t <= last_t - 7.0]
    if len(pre) < 5:
        return False
    pre_level = _med(pre)
    elev = [(t, y) for t, y in tail if y > pre_level + 0.25]
    if not (2 <= len(elev) <= 5):
        return False
    # The elevated readings must be one coherent run at the very
    # end, not scattered exceedances: with thousands of tail
    # readings, pure noise alone puts a few above any threshold.
    # So they must span at most 4 days, reach the last reading, and
    # have at most one non-elevated reading between them.
    if elev[-1][0] - elev[0][0] > 4.0:
        return False
    if tail[-1][0] - elev[-1][0] > 1.0:
        return False
    between = [y for t, y in tail
               if elev[0][0] <= t <= elev[-1][0]
               and y <= pre_level + 0.25]
    if len(between) > 1:
        return False
    # The tail span is measured from the midpoint between the last
    # pre-departure reading and the first elevated one.
    first_e = elev[0][0]
    pre_dep = [t for t, y in fit if t < first_e]
    if not pre_dep:
        return False
    mid = 0.5 * (pre_dep[-1] + first_e)
    if last_t - mid >= 7.0:
        return False
    # Not a decaying transient: the last elevated reading must not
    # have fallen most of the way back to the pre level.
    if elev[-1][1] < pre_level + 0.5 * (elev[0][1] - pre_level):
        return False
    # Not a return to a level the series held before: no sustained
    # stretch earlier (at least seven readings) within 0.15 log of
    # the tail level.  A short window is too noisy: with wide
    # baseline noise any four readings can look like the tail level.
    tail_level = _med([y for _, y in elev])
    earlier = [(t, y) for t, y in fit if t < first_e - 1.0]
    for j in range(len(earlier) - 6):
        window = earlier[j:j + 7]
        if window[-1][0] - window[0][0] < 5.0:
            continue
        if _med([y for _, y in window]) > tail_level - 0.15:
            return False
    return True


def refine_onset(ta, ya, keep, approx_t, pre_level, halfwidth=14.0,
                 window=20.0):
    """Refine the onset on the raw fitted readings near approx_t.

    Grid-searches a step / short ramp / rising-line transition and
    returns (tau, ramp_days, model).  Uses a Huber-style robust cost.
    The tau grid stays within halfwidth of approx_t, and the fitted
    points within window: a locator firing is already the first
    exceedance, so it only needs a small correction, while a gradual
    rise needs a wide grid (the level crosses the detection
    threshold long after the kink) and a wide point window, so the
    fit can see the late readings that pin the kink down.
    """
    pts = [(ta[i], ya[i]) for i in range(len(ta))
           if keep[i] and abs(ta[i] - approx_t) <= window]
    if len(pts) < 8:
        return approx_t, 0.0, "step"
    pts.sort()
    # A 30,000-reading case puts ~10,000 points in the window; the
    # grid search is quadratic in that, so subsample uniformly to at
    # most 2,000 points (time coverage is preserved, and 2,000 is far
    # more than a robust Huber fit needs).  This keeps the worst case
    # well inside the 1.2 s per-case cap.
    if len(pts) > 2000:
        step = len(pts) // 2000
        pts = pts[::step]
    ts = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    lo_t = max(ts[0], approx_t - halfwidth)
    hi_t = min(ts[-1], approx_t + halfwidth)
    if hi_t - lo_t < 1.0:
        return approx_t, 0.0, "step"

    def huber_cost(pred):
        c = 0.0
        for y, p in zip(ys, pred):
            r = abs(y - p)
            c += r * r if r <= 0.35 else 0.7 * r - 0.1225
        return c

    best = None
    # candidate taus on a 0.5-day grid (the checker tolerance is
    # +/-4 days, so 0.5-day resolution is plenty)
    tau = lo_t
    taus = []
    while tau <= hi_t + 1e-9:
        taus.append(tau)
        tau += 0.5
    for tau in taus:
        pre = [y for t, y in pts if t < tau - 1.0]
        post = [y for t, y in pts if t > tau + 1.0]
        if len(pre) < 3 or len(post) < 3:
            continue
        l0 = _med(pre)
        l1 = _med(post)
        if l1 - l0 < 0.10:
            continue
        # step
        pred = [l0 if t < tau else l1 for t in ts]
        c = huber_cost(pred)
        if best is None or c < best[0]:
            best = (c, tau, 0.0, "step")
        # ramp of d days
        for d in (0.5, 1.0, 2.0, 4.0):
            pred = []
            for t in ts:
                if t < tau:
                    pred.append(l0)
                elif t >= tau + d:
                    pred.append(l1)
                else:
                    f = (t - tau) / d
                    pred.append(l0 + (l1 - l0) * f)
            c = huber_cost(pred)
            if c < best[0]:
                best = (c, tau, d, "ramp")
        # rising line after tau: slope from post medians
        post_ts = [t for t, y in pts if t > tau + 1.0]
        post_ys = [y for t, y in pts if t > tau + 1.0]
        if len(post_ts) >= 5:
            # robust slope: (median of last third) - (median of first third)
            k = len(post_ts) // 3
            if k >= 2:
                early = _med(post_ys[:k])
                late = _med(post_ys[-k:])
                span = post_ts[-1] - post_ts[0]
                if span > 5.0:
                    slope = (late - early) / span
                    if slope > 0.0:
                        pred = [l0 if t < tau else l0 + slope * (t - tau)
                                for t in ts]
                        c = huber_cost(pred)
                        if c < best[0]:
                            best = (c, tau, 0.0, "rise")
            # (A quadratic post-onset model was tried here: it fit
            # the synthetic rises slightly better, but its extra
            # flexibility let it place an early kink on dev-1 and
            # fit dev-4's step as a gradual rise, breaking two of
            # the eight real dev cases.  Reverted.)
    if best is None:
        return approx_t, 0.0, "step"
    tau, ramp, model = best[1], best[2], best[3]
    # A gradual rise is detected late: the level needs time to
    # accumulate the detection threshold, so the grid onset sits well
    # after the kink -- and in a short window a slow rise looks like
    # a ramp between two levels, so the grid often picks 'ramp'
    # instead of 'rise'.  When the full post period keeps climbing
    # (a genuine step with a short ramp flattens out instead),
    # back-extrapolate the post-onset line to the pre level.  The
    # slope comes from the whole post span (median of the last third
    # minus median of the first third), which is robust to noise and
    # to the operating levels.  Only trust the extrapolation when it
    # moves the onset clearly earlier (over 6 days); a small move is
    # noise, and the grid onset is already the better estimate then.
    all_post = [(ta[i], ya[i]) for i in range(len(ta))
                if keep[i] and ta[i] > tau + 1.0]
    pre_all = [ya[i] for i in range(len(ta))
               if keep[i] and ta[i] < tau - 1.0]
    if len(pre_all) >= 3 and len(all_post) >= 9:
        l0 = _med(pre_all)
        all_post.sort()
        k = max(3, len(all_post) // 3)
        t_a = _med([t for t, _ in all_post[:k]])
        t_b = _med([t for t, _ in all_post[-k:]])
        y_a = _med([y for _, y in all_post[:k]])
        y_b = _med([y for _, y in all_post[-k:]])
        if t_b - t_a > 10.0 and y_b - y_a >= 0.25:
            slope_avg = (y_b - y_a) / (t_b - t_a)
            # Early-post slope: for a slowing rise the level climbs
            # fast then flattens, so the whole-post average slope is
            # far below the slope at the kink, and extrapolating with
            # it jumps decades too early.  Take the steeper of the
            # two; for a linear rise they agree.
            h = max(3, len(all_post) // 4)
            t_e1 = _med([t for t, _ in all_post[:h]])
            t_e2 = _med([t for t, _ in all_post[h:2 * h]])
            y_e1 = _med([y for _, y in all_post[:h]])
            y_e2 = _med([y for _, y in all_post[h:2 * h]])
            slope_early = ((y_e2 - y_e1) / (t_e2 - t_e1)
                           if t_e2 - t_e1 > 2.0 else 0.0)
            slope = max(slope_avg, slope_early)
            # A steep slope means the locator already fired within a
            # few days of the kink; extrapolating then only adds
            # noise.
            if slope < 0.06:
                tau_x = t_a - (y_a - l0) / slope
                if tau - tau_x > 6.0 and tau_x >= ta[0]:
                    return tau_x, 0.0, "rise"
    return tau, ramp, model


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    active = floor_split(t, v)
    ta = [t[i] for i in range(n) if active[i]]
    ya = [math.log(v[i]) for i in range(n) if active[i]]
    na = len(ta)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitches kept as timestamps).
    if ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None

    keep = deglitch_mask(ta, ya)
    bt, bl = bin_medians(ta, ya, keep)
    # Two complementary triggers: the global change-point gate catches
    # slow, gradual rises, and the sequential locator catches sharp
    # steps and short spikes the variance gate is blind to.
    dep = detect_departure(bt, bl)
    located = locate_onset(bt, bl, ta, ya, keep)
    if located is not None:
        # The locator fires where the level first leaves the band it
        # was just in; the global split is where a line starts to
        # fit, which is early for a rise that steepens.
        approx_t = located
        pre_level = dep[1] if dep is not None else None
        halfwidth = 7.0
        window = 20.0
    elif dep is not None:
        approx_t = bt[dep[0]]
        pre_level = dep[1]
        halfwidth = 14.0
        window = 20.0
    else:
        # No departure anywhere: the only remaining question is a
        # rule-C tail, which the global gate cannot see.
        if rule_c_tail(ta, ya, keep):
            return "insufficient_data", None
        return "no_change", None
    tau, ramp, tmodel = refine_onset(ta, ya, keep, approx_t, pre_level,
                                     halfwidth, window)

    # Pre-onset baseline from fitted readings well before tau.
    pre_vals = [ya[i] for i in range(na)
                if keep[i] and ta[i] < tau - 1.0]
    if len(pre_vals) >= 3:
        l0 = _med(pre_vals)
    elif pre_level is not None:
        l0 = pre_level
    else:
        pre_all = [ya[i] for i in range(na) if ta[i] < tau - 1.0]
        l0 = _med(pre_all) if pre_all else ya[0]
    post_idx = [i for i in range(na) if keep[i] and ta[i] >= tau]
    # Confirmed-change requirements, counted on the full active set
    # (glitches included) so a change is not confirmed on too little.
    pre_act = [ta[i] for i in range(na) if ta[i] < tau]
    post_act = [ta[i] for i in range(na) if ta[i] >= tau]
    pre_span = (pre_act[-1] - pre_act[0]) if len(pre_act) >= 2 else 0.0
    post_span = (post_act[-1] - post_act[0]) if len(post_act) >= 2 else 0.0
    if len(pre_act) < 6 or pre_span < 10.0:
        return "insufficient_data", None
    if len(post_act) < 7 or post_span < 14.0:
        # Rule C: a short elevated tail at the very end.
        if rule_c_tail(ta, ya, keep):
            return "insufficient_data", None
        # A departure that decays back right away is a transient.
        if _decays_back(ta, ya, keep, tau, l0):
            return "no_change", None
        return "insufficient_data", None

    # Post-onset shape.
    return _shape(ta, ya, keep, tau, ramp, l0)


def _decays_back(ta, ya, keep, tau, l0):
    """True when post-onset readings fall back to the pre level."""
    post = [ya[i] for i in range(len(ta)) if keep[i] and ta[i] >= tau]
    if len(post) < 3:
        return False
    late = post[-min(3, len(post)):]
    return _med(late) < l0 + 0.15


def _shape(ta, ya, keep, tau, ramp, l0):
    """Classify a confirmed departure by its post-onset shape."""
    post = [(ta[i], ya[i]) for i in range(len(ta))
            if keep[i] and ta[i] >= tau]
    if not post:
        return "no_change", None
    t_end = post[-1][0]
    span = t_end - tau
    settle = tau + ramp + 1.0
    early = [y for t, y in post if settle <= t <= settle + max(3.0, 0.25 * span)]
    mid = [y for t, y in post
           if tau + 0.4 * span <= t <= tau + 0.6 * span]
    late = [y for t, y in post if t >= tau + 0.7 * span]
    end = [y for t, y in post[-5:]]
    l_early = _med(early) if early else _med([y for _, y in post[:3]])
    l_mid = _med(mid) if mid else l_early
    l_late = _med(late) if late else l_early
    l_end = _med(end)
    # 95th percentile: a brief overshoot on a step must not count as
    # a peak (too few readings to reach it), while a genuine spike
    # holds its peak over several readings and does.
    l_peak = sorted(y for _, y in post)[int(0.95 * (len(post) - 1))]
    # Spike: a clear peak, then a sustained return toward the old
    # level.  The return is judged on the median of the last 30% of
    # the post span (many readings, not the noisy last few) and on the
    # drop from the peak: a recovery is "mostly" toward the baseline,
    # not necessarily within a few percent of it, while a step's
    # plateau sits at its peak level.
    if (l_peak - l_late >= math.log(1.5) and l_late - l0 <= math.log(1.45)
            and _sustained_return(post, l0, l_peak)):
        return "spike_recovery", tau
    # Rise: the level keeps climbing through the end.
    if l_late - l_early >= math.log(1.30) or l_late - l_mid >= math.log(1.25):
        return "sustained_rise", tau
    # Step: a new plateau that holds.
    return "step_stable", tau


def _sustained_return(post, l0, l_peak):
    """True when, after the peak, readings sit near l0 for a while."""
    peak_t = None
    for t, y in post:
        if y >= l_peak - 0.05:
            peak_t = t
            break
    if peak_t is None:
        return False
    after = [(t, y) for t, y in post if t > peak_t]
    near = [y for t, y in after if abs(y - l0) <= math.log(1.3)]
    if len(near) < 4:
        return False
    times = [t for t, y in after if abs(y - l0) <= math.log(1.3)]
    return times[-1] - times[0] >= 3.0


def solve_case(data):
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if label in CHANGES:
        if onset is None:
            onset = t[0]
        onset = min(max(onset, t[0]), t[-1])
        return {"label": label, "onset_time": round(float(onset), 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.read())
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
