"""
CS3130 Project 1 - Polynomial Evaluation Algorithm Comparison

Polynomial:  P_n(x) = 1 + x + 2x^2 + 3x^3 + ... + n*x^n
Coefficients: a_0 = 1,  a_k = k  for k >= 1

Three algorithms compared:
  1. Brute Force        -- compute x^k with a plain for-loop  [O(n^2) mults]
  2. Repeated Squaring  -- fast exponentiation per term        [O(n log n) mults]
  3. Horner Rule        -- nested evaluation                   [O(n) mults]
"""

import ctypes
import sys
import time

# Allow converting very large integers to strings
sys.set_int_max_str_digits(10_000_000)


# ---------------------------------------------------------------------------
# Helper: return the coefficient of x^k
# ---------------------------------------------------------------------------
def coeff(k):
    return 1 if k == 0 else k


# ---------------------------------------------------------------------------
# Algorithm 1: Brute Force
#   For each term k, compute x^k by multiplying x exactly k times in a loop.
#   No built-in power function is used.
# ---------------------------------------------------------------------------
def brute_force(n, x):
    total = 0
    for k in range(n + 1):
        power = 1
        for _ in range(k):          # k plain multiplications from scratch
            power *= x
        total += coeff(k) * power
    return total


# ---------------------------------------------------------------------------
# Algorithm 2: Repeated Squaring
#   Compute each monomial x^k via recursive fast exponentiation.
# ---------------------------------------------------------------------------
def _fast_pow(base, exp):
    """Compute base^exp using repeated squaring (recursive, no built-in pow)."""
    if exp == 0:
        return 1
    if exp % 2 == 0:
        half = _fast_pow(base, exp // 2)
        return half * half
    return base * _fast_pow(base, exp - 1)


def repeated_squaring(n, x):
    total = 0
    for k in range(n + 1):
        total += coeff(k) * _fast_pow(x, k)
    return total


# ---------------------------------------------------------------------------
# Algorithm 3: Horner Rule
#   P_n(x) = a_0 + x*(a_1 + x*(a_2 + ... + x*(a_{n-1} + x*a_n)...))
#   Evaluate right-to-left in a single linear pass.
# ---------------------------------------------------------------------------
def horner(n, x):
    result = coeff(n)                       # start with leading coefficient a_n
    for k in range(n - 1, -1, -1):
        result = coeff(k) + x * result
    return result


# ---------------------------------------------------------------------------
# Overflow simulation
#   Python integers never overflow natively.  ctypes.c_int64 truncates every
#   intermediate value to a signed 64-bit integer, reproducing the silent
#   wraparound of C/C++ long long arithmetic.
# ---------------------------------------------------------------------------
def _to_i64(val):
    """Truncate a Python int to the range of a signed 64-bit integer."""
    return ctypes.c_int64(val).value


def brute_force_int64(n, x):
    """Brute force with simulated 64-bit integer overflow (C/C++ behavior)."""
    total = 0
    for k in range(n + 1):
        power = 1
        for _ in range(k):
            power = _to_i64(power * x)
        total = _to_i64(total + _to_i64(coeff(k) * power))
    return total


# ---------------------------------------------------------------------------
# Timing wrapper
# ---------------------------------------------------------------------------
def run_timed(func, n, x):
    t0 = time.perf_counter()
    result = func(n, x)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, elapsed_ms


# ===========================================================================
# EXPERIMENT 0: Overflow Demonstration
#   Values other than n=25, x=123 as required by the assignment.
#   For n=26, x=150 the accumulated int64 sum wraps to a negative value.
# ===========================================================================
print("=" * 65)
print("EXPERIMENT 0: Overflow Demonstration (simulated int64)")
print("=" * 65)
n0, x0 = 26, 150
result0 = brute_force_int64(n0, x0)
print(f"  n = {n0},  x = {x0}")
print(f"  Brute Force (int64): P_{n0}({x0}) = {result0}")
if result0 < 0:
    print("  => NEGATIVE result -- integer overflow confirmed!\n")
else:
    print("  => No overflow visible; try larger n or x.\n")


# ===========================================================================
# EXPERIMENT 1: Small Input -- Correctness Check
# ===========================================================================
print("=" * 65)
print("EXPERIMENT 1: Small Input Correctness Check (n=5, x=2)")
print("=" * 65)
n1, x1 = 5, 2
r1_bf, t1_bf = run_timed(brute_force,       n1, x1)
r1_rs, t1_rs = run_timed(repeated_squaring, n1, x1)
r1_hr, t1_hr = run_timed(horner,            n1, x1)

print(f"  Brute Force:        P_{n1}({x1}) = {r1_bf:<10}  Time: {t1_bf:.6f} ms")
print(f"  Repeated Squaring:  P_{n1}({x1}) = {r1_rs:<10}  Time: {t1_rs:.6f} ms")
print(f"  Horner Rule:        P_{n1}({x1}) = {r1_hr:<10}  Time: {t1_hr:.6f} ms")
print(f"  All results match:  {r1_bf == r1_rs == r1_hr}\n")


# ===========================================================================
# EXPERIMENT 2: Large Input -- Efficiency Comparison
#   n=3500, x=9999 makes Brute Force run ~3.2 seconds on a typical machine.
#   Adjust n2 / x2 if needed so Brute Force stays in the 2-5 second window.
# ===========================================================================
n2, x2 = 3500, 9999
print("=" * 65)
print(f"EXPERIMENT 2: Large Input (n={n2}, x={x2})")
print("  (Adjust n2/x2 until Brute Force takes 2-5 seconds)")
print("=" * 65)

r2_bf, t2_bf = run_timed(brute_force,       n2, x2)
r2_rs, t2_rs = run_timed(repeated_squaring, n2, x2)
r2_hr, t2_hr = run_timed(horner,            n2, x2)

print(f"  Brute Force:        Time = {t2_bf:>12.3f} ms  ({t2_bf/1000:.3f} s)")
print(f"  Repeated Squaring:  Time = {t2_rs:>12.3f} ms  ({t2_rs/1000:.3f} s)")
print(f"  Horner Rule:        Time = {t2_hr:>12.3f} ms  ({t2_hr/1000:.3f} s)\n")

# --- Digit count ---
s_bf = str(r2_bf)
s_rs = str(r2_rs)
s_hr = str(r2_hr)
m_bf, m_rs, m_hr = len(s_bf), len(s_rs), len(s_hr)

print(f"  Digit count  --  Brute Force: {m_bf},  "
      f"Repeated Squaring: {m_rs},  Horner: {m_hr}")
print(f"  Digit counts match: {m_bf == m_rs == m_hr}\n")

# --- Same-portion digit comparison ---
# Positions a..b (1-indexed), satisfying 1 < a < b < m and 10 < b-a < 20
m = m_bf
a = m // 4
b = a + 15
print(f"  Digits at positions {a} to {b} (1-indexed, span = {b - a}):")
print(f"    Brute Force:       {s_bf[a-1:b]}")
print(f"    Repeated Squaring: {s_rs[a-1:b]}")
print(f"    Horner Rule:       {s_hr[a-1:b]}")
print(f"    Portions match:    {s_bf[a-1:b] == s_rs[a-1:b] == s_hr[a-1:b]}")
