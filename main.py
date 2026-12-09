"""Exact 0/1 knapsack batch solver.

Reads the only file in /input (<id>.in) and writes answers to
/output/<id>.out, one maximum total value per case.

Method per case (cheapest estimated):
  * all usable items fit        -> sum of values
  * branch and bound (density order, fractional bound, node budget
    scaled to the fallback cost) -- settles most random shapes fast
  * DP over capacity, packed into one big integer (SWAR: one field per
    capacity, parallel add / parallel max in C-implemented bigint ops)
  * DP over value, likewise packed (one field per value, min weight)
  * meet in the middle for small n
  * Pareto frontier as an exact fallback
For a capacity DP with many more items than capacities, items are first
reduced per weight to the floor(W / w) most valuable ones of that weight
(no feasible set uses more), which collapses e.g. N=20000, W=60.
"""

import os
from bisect import bisect_right
from itertools import accumulate
from operator import itemgetter

_INF = float("inf")


def _value_bound(items, cap, total_value):
    """Upper bound on the answer: at most k items fit, where k is how many
    of the lightest items fit, so the answer is at most the k largest
    values. Often far below the total value, narrowing the packed DP."""
    if len(items) < 40:
        return total_value
    prefix = list(accumulate(sorted(w for w, v in items)))
    k = bisect_right(prefix, cap)
    if k >= len(items):
        return total_value
    bound = sum(sorted((v for w, v in items), reverse=True)[:k])
    return bound if bound < total_value else total_value


def _dp_capacity(items, cap, total_value):
    """Max value with weight <= cap. items: (weight, value), weight<=cap."""
    # Field width: every field value stays < 2**(width-1), so the top bit
    # of each field is a guard bit for the parallel compare.
    width = _value_bound(items, cap, total_value).bit_length() + 1
    if width < 2:
        width = 2
    all_bits = (1 << ((cap + 1) * width)) - 1
    ones = all_bits // ((1 << width) - 1)  # 1 in every field
    high = ones << (width - 1)  # guard bit of every field
    dp = 0  # dp[c] = best value with weight <= c, packed by capacity c
    cache = {}
    for weight, value in items:
        entry = cache.get(weight)
        if entry is None:
            shift = weight * width
            # Fields below `weight` must not receive the candidate.
            entry = (shift, all_bits ^ ((1 << shift) - 1))
            cache[weight] = entry
        shift, mask = entry
        cand = ((dp << shift) + value * ones) & mask
        # Parallel max(dp, cand): guard bits of ((dp|high)-cand) mark the
        # fields where dp >= cand; expand each to a full-field mask.
        ge = ((dp | high) - cand) & high
        full = (ge - (ge >> (width - 1))) | ge
        dp = cand ^ ((dp ^ cand) & full)
    return dp >> (cap * width)


def _dp_value(items, cap, total_value):
    """Max value with weight <= cap, DP over total value (min weight)."""
    # Fields hold weights up to cap+1 (the unreachable sentinel); a
    # candidate adds at most cap more, so keep 2*cap+1 below the guard bit.
    width = (2 * cap + 1).bit_length() + 1
    total_value = _value_bound(items, cap, total_value)
    all_bits = (1 << ((total_value + 1) * width)) - 1
    ones = all_bits // ((1 << width) - 1)
    high = ones << (width - 1)
    sentinel = cap + 1
    sentinel_bc = sentinel * ones
    dp = sentinel_bc - sentinel  # dp[0] = 0, every other field sentinel
    cache = {}
    for weight, value in items:
        entry = cache.get(value)
        if entry is None:
            shift = value * width
            low = sentinel_bc & ((1 << shift) - 1)
            entry = (shift, all_bits ^ ((1 << shift) - 1), low)
            cache[value] = entry
        shift, mask, low = entry
        cand = (((dp << shift) + weight * ones) & mask) | low
        # Parallel min(dp, cand).
        ge = ((dp | high) - cand) & high
        full = (ge - (ge >> (width - 1))) | ge
        dp = dp ^ ((dp ^ cand) & full)
    # Highest field whose weight is below the sentinel.
    ge = ((dp | high) - sentinel_bc) & high
    return ((high ^ ge).bit_length() - 1) // width


def _branch_and_bound(items, cap, node_limit):
    """Density-ordered branch and bound with a fractional-knapsack bound.

    Returns the exact answer, or None if the node limit is exceeded (the
    caller then falls back to a DP / meet in the middle). The bound is a
    float, but pruning requires bound <= best, a full integer below the
    next value that could improve on best, while float error here is
    orders of magnitude smaller than 1 (values are at most about 2e13).
    Near-equal densities make the bound useless, so those abort at once.
    """
    ordered = sorted(items, key=lambda item: item[1] / item[0], reverse=True)
    n = len(ordered)
    if n >= 24:
        top_w, top_v = ordered[0]
        low_w, low_v = ordered[-1]
        if top_v * low_w < 2 * low_v * top_w:
            return None
    weights = [w for w, v in ordered]
    values = [v for w, v in ordered]
    cum_w = [0] + list(accumulate(weights))
    cum_v = [0] + list(accumulate(values))
    best = max(values)
    room = cap
    greedy = 0
    for weight, value in ordered:
        if weight <= room:
            room -= weight
            greedy += value
    if greedy > best:
        best = greedy
    nodes = 0
    stack = [(0, cap, 0)]
    while stack:
        i, room, value = stack.pop()
        nodes += 1
        if nodes > node_limit:
            return None
        if value > best:
            best = value
        if i >= n:
            continue
        # Fractional bound: take items i..j-1 whole, item j fractionally.
        j = bisect_right(cum_w, cum_w[i] + room, i, n + 1) - 1
        bound = value + (cum_v[j] - cum_v[i])
        if j < n:
            bound += (room - (cum_w[j] - cum_w[i])) * values[j] / weights[j]
        if bound <= best:
            continue
        stack.append((i + 1, room, value))
        weight = weights[i]
        if weight <= room:
            stack.append((i + 1, room - weight, value + values[i]))
    return best


def _meet_in_middle(items, cap):
    half = len(items) // 2

    def enumerate_subsets(part):
        weights = [0]
        values = [0]
        for weight, value in part:
            weights += [x + weight for x in weights]
            values += [x + value for x in values]
        return weights, values

    a_weights, a_values = enumerate_subsets(items[:half])
    b_weights, b_values = enumerate_subsets(items[half:])
    # Pareto frontier of the first half: weight ascending, value strictly
    # increasing (prefix maximum over subsets sorted by weight).
    pairs = sorted(zip(a_weights, a_values))
    front_w = []
    front_v = []
    best = -1
    for weight, value in pairs:
        if weight > cap:
            break
        if value > best:
            best = value
            front_w.append(weight)
            front_v.append(value)
    # Second half in decreasing weight: remaining room only grows, so the
    # frontier pointer only moves forward.
    answer = 0
    j = 0
    last = len(front_w) - 1
    for weight, value in sorted(zip(b_weights, b_values), reverse=True):
        if weight > cap:
            continue
        room = cap - weight
        while j < last and front_w[j + 1] <= room:
            j += 1
        total = value + front_v[j]
        if total > answer:
            answer = total
    return answer


def _pareto(items, cap):
    front_w = [0]
    front_v = [0]
    for weight, value in items:
        new_w = []
        new_v = []
        i = j = 0
        size = len(front_w)
        best = -1
        while i < size or j < size:
            if j < size and front_w[j] + weight > cap:
                j = size
            if i < size and (j >= size or front_w[i] <= front_w[j] + weight):
                cand_w, cand_v = front_w[i], front_v[i]
                i += 1
            elif j < size:
                cand_w, cand_v = front_w[j] + weight, front_v[j] + value
                j += 1
            else:
                break
            if cand_v > best:
                best = cand_v
                if new_w and new_w[-1] == cand_w:
                    new_v[-1] = cand_v
                else:
                    new_w.append(cand_w)
                    new_v.append(cand_v)
        front_w, front_v = new_w, new_v
    return front_v[-1]


def _reduce_by_weight(items, cap):
    """Keep, per weight w, only the floor(cap/w) most valuable items."""
    buckets = [[] for _ in range(cap + 1)]
    for weight, value in items:
        buckets[weight].append(value)
    reduced = []
    for weight in range(1, cap + 1):
        bucket = buckets[weight]
        if bucket:
            keep = cap // weight
            if len(bucket) > keep:
                bucket.sort(reverse=True)
                del bucket[keep:]
            reduced.extend((weight, value) for value in bucket)
    return reduced


def _solve_case(weights, values, cap):
    if sum(weights) <= cap:
        return sum(values)
    items = [(w, v) for w, v in zip(weights, values) if w <= cap and v]
    if not items:
        return 0
    if sum(map(itemgetter(0), items)) <= cap:
        return sum(map(itemgetter(1), items))
    # Reduction pays when items far outnumber the per-weight quotas
    # (their total is about cap * (ln cap + 1)); it is valid for every
    # method below, since no feasible set uses more of one weight.
    if cap <= 20_000 and len(items) > 3 * cap:
        items = _reduce_by_weight(items, cap)
        if sum(map(itemgetter(0), items)) <= cap:
            return sum(map(itemgetter(1), items))
    total_value = sum(map(itemgetter(1), items))
    n = len(items)

    # Estimated fallback times in nanoseconds, calibrated on the packed
    # DP (bigint work proportional to items x packed bits) and on
    # meet in the middle (work proportional to 2**(n/2)).
    if cap <= 2_000_000:
        cap_cost = n * (cap + 1) * (total_value.bit_length() + 1) * 0.45
    else:
        cap_cost = _INF
    if total_value <= 2_000_000:
        val_cost = (
            n * (total_value + 1) * ((2 * cap + 1).bit_length() + 1) * 0.45
        )
    else:
        val_cost = _INF
    mitm_cost = (1 << ((n + 1) // 2)) * 1200 if n <= 40 else _INF
    fallback = min(cap_cost, val_cost, mitm_cost)

    # Branch and bound usually settles these shapes in a few hundred
    # nodes; give it a node budget worth roughly the fallback time, so a
    # hard case (near-equal densities, or many tiny values where the
    # value DP is the fallback) wastes at most about that before
    # falling back.
    if fallback > 60_000 and not (
        val_cost == fallback and n >= 200 and total_value <= 3000
    ):
        node_limit = 50_000 if fallback == _INF else int(fallback / 900) + 50
        answer = _branch_and_bound(items, cap, node_limit)
        if answer is not None:
            return answer

    if mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return _meet_in_middle(items, cap)
    if cap_cost <= val_cost and cap_cost < _INF:
        return _dp_capacity(items, cap, total_value)
    if val_cost < _INF:
        return _dp_value(items, cap, total_value)
    return _pareto(items, cap)


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    total_cases = nums[0]
    pos = 1
    answers = []
    for _ in range(total_cases):
        count = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        end = pos + 2 * count
        if count == 0 or cap == 0:
            answers.append("0")
        else:
            answers.append(
                str(_solve_case(nums[pos:end:2], nums[pos + 1:end:2], cap))
            )
        pos = end
    return "\n".join(answers) + "\n"


def main():
    names = [name for name in os.listdir("/input") if name.endswith(".in")]
    name = names[0]
    with open(os.path.join("/input", name), "rb") as handle:
        data = handle.read()
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", name[:-3] + ".out"), "w") as handle:
        handle.write(solve(data))


if __name__ == "__main__":
    main()
