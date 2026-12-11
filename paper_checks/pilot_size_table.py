"""How many pilot organisations does a group need? (TODO.md 9.3 (c), answer to G2's "how much real data")

Usage: pilot_size_table.py [delta_g, default 0.025] [--latex]

Hoeffding-Serfling radius for the mean of a finite population of N values in [0, 1], sampled without
replacement (the bound of the supplementary material, `sim.bounds.hoeffding_serfling_halfwidth`):
    r(n, N) = sqrt((1 - (n - 1) / N) ln(1 / delta_g) / (2 n)).
For each N the table gives the smallest n with r <= 0.10 and r <= 0.05. The radius bounds how far the
certified mean mis-set mass of a group can lie above the pilot's mean (main certificate), and how far the
certified mean utility can lie below the pilot's mean for one fixed package (GUARD-split, where only the
certification half of the pilot counts, so the pilot must be twice as large). The betting bound is never
looser in practice. Pure arithmetic: reads no data.

`radius`, `needed` and `table` are imported by verify_numbers.py and make_supp_tables.py.
"""
import math
import sys

SIZES = (15, 20, 27, 38, 100, 500, 2000, math.inf)
RADII = (0.10, 0.05)
DELTA_G = 0.025          # delta = 0.1 split equally over the four groups


def radius(n: int, N: float, delta: float = DELTA_G) -> float:
    return math.sqrt((1 - (n - 1) / N) * math.log(1 / delta) / (2 * n))


def needed(N: float, r: float, delta: float = DELTA_G):
    """Smallest n with radius <= r, or None if not even n = N - 1 is enough (a census leaves nothing to bound)."""
    size = N if math.isfinite(N) else 1e12
    n = 1
    while n < size and radius(n, size, delta) > r:
        n += 1
    return n if n < size else None


def table(delta: float = DELTA_G) -> list:
    """[(N, n for radius 0.10, n for radius 0.05)], None meaning a census."""
    return [(N, *(needed(N, r, delta) for r in RADII)) for N in SIZES]


def _cell(n, N: float) -> tuple:
    if n is None:
        return "census", "100%"
    return str(n), ("-" if not math.isfinite(N) else f"{n / N:.0%}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    delta = float(args[0]) if args else DELTA_G
    print(f"delta_g = {delta}")
    print(f"{'N':>8} {'n (r<=0.10)':>12} {'share':>7} {'n (r<=0.05)':>12} {'share':>7}")
    rows = table(delta)
    for N, n1, n2 in rows:
        (c1, s1), (c2, s2) = _cell(n1, N), _cell(n2, N)
        print(f"{N:>8} {c1:>12} {s1:>7} {c2:>12} {s2:>7}")
    print("\nradius at the AASB pilots (rho = 0.2, 0.3, 0.5 of N = 15 / 38):")
    for N in (15, 38):
        for rho in (0.2, 0.3, 0.5):
            n = max(1, round(rho * N))
            print(f"  N = {N}, n = {n}: r = {radius(n, N, delta):.3f}")
    if "--latex" in sys.argv:
        print("\n% LaTeX rows: N & n (0.10) & n (0.05)")
        for N, n1, n2 in rows:
            label = r"$\infty$" if not math.isfinite(N) else f"{int(N):,}".replace(",", "{,}")
            print(f"{label} & {_cell(n1, N)[0]} & {_cell(n2, N)[0]} \\\\")
