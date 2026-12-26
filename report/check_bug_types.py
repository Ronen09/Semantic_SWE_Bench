"""Reproduce the exploratory patch-level test from the report's bug table."""
from collections import Counter
from math import exp, factorial
from random import Random

# Rows in table order, each giving (unflagged, flagged).
rows = [(264, 38), (28, 6), (31, 2), (4, 1), (16, 0),
        (69, 12), (171, 10), (178, 19), (27, 0)]
totals = [a + b for a, b in rows]
flags = [b for a, b in rows]
population = [i for i, n in enumerate(totals) for _ in range(n)]
expected = [n * sum(flags) / len(population) for n in totals]


def pearson(counts):
    # The two deviations in each row are equal in magnitude.
    return sum((c - e)**2 * (1 / e + 1 / (n - e))
               for c, e, n in zip(counts, expected, totals))


if __name__ == "__main__":
    observed = pearson(flags)
    # Chi-square survival function for eight degrees of freedom.
    t = observed / 2
    print("Pearson X2:", observed, "asymptotic p:",
          exp(-t) * sum(t**k / factorial(k) for k in range(4)))
    rng = Random(42)
    trials = 100_000
    hits = 0
    for _ in range(trials):
        counts = Counter(rng.sample(population, sum(flags)))
        simulated = pearson(counts[i] for i in range(len(rows)))
        hits += simulated >= observed - 1e-10
    print("Extreme draws:", hits, "Monte Carlo p:", (hits + 1) / (trials + 1))
