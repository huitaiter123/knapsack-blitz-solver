"""Fast exact 0/1 knapsack solver for Knapsack Blitz.

Reads the batch of cases from /input/<id>.in, writes one answer per
case to /output/<id>.out. Every case meets at least one of four bounds,
so the solver picks the cheapest exact method per case:

  * every usable item fits -> sum of values
  * n * W small -> DP over capacities
  * n * total value small -> DP over values (min weight per value)
  * n <= 30 -> meet in the middle
"""
import os
import sys
from bisect import bisect_right

INF = 1 << 62


def solve_case(items, W):
    # items: usable only (weight <= W, value > 0); value-0 items never help.
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    # Cost estimates (work units) for each method. The bounds in the
    # rules are on the products n*W and n*total_value, not on W or the
    # total value alone: a DP whose product is over 2,000,000 is not
    # a fast method for this case, however small W looks by itself.
    cap_cost = n * W if n * W <= 2000000 else INF
    val_cost = n * total_v if n * total_v <= 2000000 else INF
    mitm_cost = n * (1 << (n // 2)) if n <= 34 else INF
    best = cap_cost
    method = 0  # 0 = capacities, 1 = values, 2 = meet in the middle
    if val_cost < best:
        best = val_cost
        method = 1
    if mitm_cost < best:
        best = mitm_cost
        method = 2
    if best == INF:
        method = 3  # no bound met: Pareto-frontier DP as a fallback

    if method == 0:
        # DP over capacities: dp[c] = best value with capacity c.
        dp = [0] * (W + 1)
        for w, v in items:
            # List-comprehension rebuild is faster than a Python loop
            # when W is in the hundreds or thousands.
            dp = dp[:w] + [dp[i] if dp[i] >= dp[i - w] + v else dp[i - w] + v
                          for i in range(w, W + 1)]
        return dp[W]

    if method == 1:
        # DP over values: dp[v] = min weight achieving value v.
        dp = [INF] * (total_v + 1)
        dp[0] = 0
        for w, v in items:
            dp = dp[:v] + [dp[i] if dp[i] <= dp[i - v] + w else dp[i - v] + w
                          for i in range(v, total_v + 1)]
        ans = 0
        for v in range(total_v, -1, -1):
            if dp[v] <= W:
                ans = v
                break
        return ans

    # Meet in the middle.
    if method == 2:
        half = n // 2
        left = items[:half]
        right = items[half:]

        def subsets(part):
            subs = [(0, 0)]
            for w, v in part:
                subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
            # Prune dominated pairs: sort by weight, keep rising values.
            subs.sort()
            pruned = []
            best_v = -1
            for sw, sv in subs:
                if sv > best_v:
                    pruned.append((sw, sv))
                    best_v = sv
            return pruned

        L = subsets(left)
        R = subsets(right)
        r_weights = [sw for sw, _ in R]
        r_values = [sv for _, sv in R]
        ans = 0
        for sw, sv in L:
            rem = W - sw
            j = bisect_right(r_weights, rem) - 1
            if j >= 0 and sv + r_values[j] > ans:
                ans = sv + r_values[j]
        return ans

    # Fallback: Pareto frontier (weight, value) pairs, pruned item by
    # item. Only reached when a case meets none of the four bounds.
    frontier = [(0, 0)]
    for w, v in items:
        merged = frontier + [(fw + w, fv + v) for fw, fv in frontier
                             if fw + w <= W]
        merged.sort()
        frontier = []
        best_v = -1
        for fw, fv in merged:
            if fv > best_v:
                frontier.append((fw, fv))
                best_v = fv
    return frontier[-1][1] if frontier else 0


def main():
    in_dir = "/input"
    in_path = None
    out_path = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            out_path = os.path.join("/output", name[:-3] + ".out")
            break
    if in_path is None:
        data = sys.stdin.buffer.read().split()
        if not data:
            return
    else:
        with open(in_path, "rb") as f:
            data = f.read().split()

    nums = list(map(int, data))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        W = nums[pos + 1]
        pos += 2
        items = []
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w <= W and v > 0:
                items.append((w, v))
        out.append(str(solve_case(items, W)))
    result = "\n".join(out)
    if out_path is None:
        sys.stdout.write(result + "\n")
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(result + "\n")


if __name__ == "__main__":
    main()
