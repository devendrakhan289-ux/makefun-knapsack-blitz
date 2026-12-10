#!/usr/bin/env python3
"""Exact 0/1 knapsack solver (make.fun Knapsack Blitz).

The grader runs one test at a time: it hands the batch in a single file
under /input/<id>.in and expects the answers in /output/<id>.out, one
line per case. Standard input is closed and standard output is not read
in the sandbox, so this program reads that input file and writes that
output file. Outside the sandbox (no /input file present) it falls back
to reading stdin and writing stdout, for local testing.

Two input shapes are accepted:

  batch:  T, then T cases, each "N W" followed by N "weight value" lines
  single: one case, "N W" followed by N "weight value" lines

The batch shape is tried first and must consume every integer exactly;
otherwise the single-case shape is used. All solving is exact -- no
heuristics, no approximation.

How it solves, after preprocessing:
  * preprocessing drops non-positive values, banks zero-weight positives
    for free, drops overweight items, GCD-scales weights and capacity,
    and returns the total at once when everything fits.
  * n <= 34: meet in the middle. The right half is reduced to its Pareto
    frontier (weights ascending, values strictly increasing) and every
    left subset binary-searches the best compatible right subset.
  * larger n: branch and bound in density order, with a fractional
    knapsack upper bound and a greedy incumbent; node budget 2,000,000.
    If the budget runs out, a sparse Pareto-frontier DP takes over
    (frontier capped at 400,000 states); if that cap is hit too, an
    unbounded branch and bound finishes the job.
  * item-level dominance deletion is deliberately NOT applied: an item
    that looks dominated can still sit in an optimal solution next to
    its dominator (two identical items are the classic case).

Only sys and bisect are imported, keeping interpreter start-up light:
CPU time is measured per run and includes start-up.
"""

import bisect
import os
import sys


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


def _mitm(n, cap, wts, vals):
    """Exact meet-in-the-middle for n <= 34."""
    half = n // 2
    left = [(0, 0)]
    for i in range(half):
        w, v = wts[i], vals[i]
        left = left + [(tw + w, tv + v) for tw, tv in left if tw + w <= cap]
    right = [(0, 0)]
    for i in range(half, n):
        w, v = wts[i], vals[i]
        right = right + [(tw + w, tv + v) for tw, tv in right if tw + w <= cap]
    right.sort()
    rw, rv = [], []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        k = bisect.bisect_right(rw, cap - w) - 1
        tot = v + (rv[k] if k >= 0 else 0)
        if tot > ans:
            ans = tot
    return ans


def _bnb(n, cap, wts, vals, budget=2000000):
    """Iterative branch and bound in density order. Returns the optimum,
    or None when the node budget is exceeded."""
    # Greedy incumbent: take in density order while items fit.
    rem = cap
    best = 0
    for i in range(n):
        if wts[i] <= rem:
            rem -= wts[i]
            best += vals[i]
    # Prefix sums for the fractional-knapsack bound.
    pre_w = [0] * (n + 1)
    pre_v = [0] * (n + 1)
    for i in range(n):
        pre_w[i + 1] = pre_w[i] + wts[i]
        pre_v[i + 1] = pre_v[i] + vals[i]

    def frac_bound(idx, room):
        """Fractional-knapsack upper bound from idx with `room` capacity
        left, returned as exact integers (base, num, den) meaning
        base + num/den. No floats: with huge values float rounding
        could shrink the bound and prune a branch holding the optimum."""
        j = bisect.bisect_right(pre_w, pre_w[idx] + room, idx, n + 1) - 1
        base = pre_v[j] - pre_v[idx]
        room -= pre_w[j] - pre_w[idx]
        if j < n and room > 0:
            return base, vals[j] * room, wts[j]
        return base, 0, 1

    stack = [(0, cap, 0)]
    nodes = 0
    while stack:
        idx, room, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return None
        if idx >= n:
            if val > best:
                best = val
            continue
        ib, num, den = frac_bound(idx, room)
        if (val + ib) * den + num <= best * den:
            continue
        w, v = wts[idx], vals[idx]
        stack.append((idx + 1, room, val))
        if w <= room:
            stack.append((idx + 1, room - w, val + v))
    return best


def _pareto(n, cap, wts, vals):
    """Sparse Pareto-frontier DP. Returns the optimum, or None when the
    frontier grows past its cap."""
    cap_states = 400000
    fw = [0]
    fv = [0]
    for i in range(n):
        w, v = wts[i], vals[i]
        nw, nv = [], []
        for a, b in zip(fw, fv):
            na = a + w
            if na <= cap:
                nw.append(na)
                nv.append(b + v)
        if not nw:
            continue
        mw, mv = [], []
        p = q = 0
        ls, ln = len(fw), len(nw)
        while p < ls and q < ln:
            if fw[p] <= nw[q]:
                mw.append(fw[p])
                mv.append(fv[p])
                p += 1
            else:
                mw.append(nw[q])
                mv.append(nv[q])
                q += 1
        if p < ls:
            mw.extend(fw[p:])
            mv.extend(fv[p:])
        if q < ln:
            mw.extend(nw[q:])
            mv.extend(nv[q:])
        pw, pv = [], []
        best = -1
        j = 0
        total = len(mw)
        while j < total:
            wj, vj = mw[j], mv[j]
            j += 1
            while j < total and mw[j] == wj:
                if mv[j] > vj:
                    vj = mv[j]
                j += 1
            if vj > best:
                pw.append(wj)
                pv.append(vj)
                best = vj
        fw, fv = pw, pv
        if len(fw) > cap_states:
            return None
    return fv[-1] if fv else 0


def solve_case(n, cap, items):
    free = 0
    wts, vals = [], []
    for w, v in items:
        if v <= 0:
            continue
        if w <= 0:
            free += v
            continue
        if w > cap:
            continue
        wts.append(w)
        vals.append(v)
    n = len(wts)
    if n == 0:
        return free
    if sum(wts) <= cap:
        return free + sum(vals)
    g = 0
    for w in wts:
        g = _gcd(g, w)
    g = _gcd(g, cap)
    if g > 1:
        cap //= g
        wts = [w // g for w in wts]
    # NOTE: no item-level dominance deletion. A dominated item can still
    # belong to an optimal solution together with its dominator, so
    # dropping dominated items would be wrong. State-level dominance
    # pruning inside the MITM / DP (a (weight, value) state beaten by
    # another state) is valid and is kept there.
    order = sorted(range(n), key=lambda i: (-vals[i] / wts[i], -vals[i]))
    wts = [wts[i] for i in order]
    vals = [vals[i] for i in order]
    if n <= 34:
        return free + _mitm(n, cap, wts, vals)
    ans = _bnb(n, cap, wts, vals)
    if ans is None:
        ans = _pareto(n, cap, wts, vals)
    if ans is None:
        ans = _bnb(n, cap, wts, vals, budget=1 << 62)
    return free + ans


def read_cases(data):
    """Parse the ints into [(n, W, items), ...], or None if unparseable."""
    if not data:
        return []
    t = data[0]
    idx = 1
    cases = []
    ok = t >= 0
    if ok:
        for _ in range(t):
            if idx + 1 >= len(data):
                ok = False
                break
            n, cap = data[idx], data[idx + 1]
            idx += 2
            if n < 0 or idx + 2 * n > len(data):
                ok = False
                break
            items = []
            for _ in range(n):
                items.append((data[idx], data[idx + 1]))
                idx += 2
            cases.append((n, cap, items))
        if ok and idx != len(data):
            ok = False
    if ok:
        return cases
    if len(data) >= 2:
        n, cap = data[0], data[1]
        if n >= 0 and len(data) == 2 + 2 * n:
            items = [(data[2 + 2 * i], data[3 + 2 * i]) for i in range(n)]
            return [(n, cap, items)]
    return None


def _read_input_file():
    """Find the grader's input file: (stem, bytes), or None to use stdin.

    The grader puts exactly one "<id>.in" file under /input (or
    $MAKEFUN_INPUT_DIR when run outside the sandbox); the stem is the
    test id used for the output file name.
    """
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return None
    ins = [name for name in names if name.endswith(".in")]
    if not ins:
        return None
    path = os.path.join(in_dir, ins[0])
    with open(path, "rb") as f:
        return ins[0][:-3], f.read()


def main():
    found = _read_input_file()
    if found is not None:
        stem, raw = found
        data = list(map(int, raw.split()))
        cases = read_cases(data)
        if cases is None:
            return
        out = [str(solve_case(n, cap, items)) for n, cap, items in cases]
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, stem + ".out"), "w") as f:
            f.write("\n".join(out))
            if out:
                f.write("\n")
        return
    data = list(map(int, sys.stdin.buffer.read().split()))
    cases = read_cases(data)
    if cases is None:
        return
    out = [str(solve_case(n, cap, items)) for n, cap, items in cases]
    sys.stdout.write("\n".join(out))
    if out:
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
