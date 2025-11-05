



import numpy as np
import pandas as pd
from math import erfc, sqrt




N_BITS = 1_000_000
SEED = 20251030
ALPHA = 0.01

print(f"\n=== Ejercicio 3: Tests NIST SP 800-22 ===")
print(f"Secuencia de {N_BITS} bits, α={ALPHA}\n")




def float_to_bits(u: np.ndarray) -> np.ndarray:
    """Convierte una secuencia U(0,1) a bits binarios (0 o 1)."""
    return (u >= 0.5).astype(np.uint8)





def frequency_test(bits: np.ndarray) -> float:
    """Monobit Frequency Test"""
    n = len(bits)
    s = 2 * np.sum(bits) - n
    p_value = erfc(abs(s) / (sqrt(n) * sqrt(2)))
    return p_value

from scipy.special import gammaincc

def block_frequency_test(bits: np.ndarray, block_size: int = 128) -> float:
    """Block Frequency Test."""
    n = len(bits)
    num_blocks = n // block_size
    if num_blocks == 0:
        return 0.0
    blocks = bits[:num_blocks * block_size].reshape(num_blocks, block_size)
    pis = np.mean(blocks, axis=1)
    chi2 = 4.0 * block_size * np.sum((pis - 0.5)**2)
    p_value = gammaincc(num_blocks / 2.0, chi2 / 2.0)
    return p_value


def runs_test(bits: np.ndarray) -> float:
    """Runs Test"""
    n = len(bits)
    pi = np.mean(bits)
    if abs(pi - 0.5) >= (2 / sqrt(n)):
        return 0.0  
    v_obs = 1 + np.sum(bits[1:] != bits[:-1])
    p_value = erfc(abs(v_obs - 2 * n * pi * (1 - pi)) /
                   (2 * sqrt(2 * n) * pi * (1 - pi)))
    return p_value

def cumulative_sums_test(bits: np.ndarray) -> float:
    """Cumulative Sums Test (Forward)"""
    x = 2 * bits - 1
    s = np.cumsum(x)
    z = max(abs(s))
    n = len(bits)
    p_value = 1.0 - np.sum([
        erfc((4 * k - 1) * z / (sqrt(n) * sqrt(2))) -
        erfc((4 * k + 1) * z / (sqrt(n) * sqrt(2)))
        for k in range(int((n / z + 1) / 4))
    ])
    return max(0, min(1, p_value))





def lcg_sequence(n: int, seed: int = 123456789, a=1664525, c=1013904223, m=2**32) -> np.ndarray:
    x = seed
    seq = np.empty(n, dtype=np.uint32)
    for i in range(n):
        x = (a * x + c) % m
        seq[i] = x
    return seq / m

def run_nist_tests(bits: np.ndarray) -> dict:
    tests = {
        "Frequency": frequency_test,
        "Block Frequency": lambda b: block_frequency_test(b, 128),
        "Runs": runs_test,
        "Cumulative Sums": cumulative_sums_test
    }
    results = {}
    for name, func in tests.items():
        p = func(bits)
        results[name] = {"p_value": p, "decision": "Pass" if p >= ALPHA else "Fail"}
    return results






u_lcg = lcg_sequence(N_BITS, seed=987654321)
bits_lcg = float_to_bits(u_lcg)
res_lcg = run_nist_tests(bits_lcg)


rng = np.random.default_rng(SEED)
u_mt = rng.random(N_BITS)
bits_mt = float_to_bits(u_mt)
res_mt = run_nist_tests(bits_mt)




df = pd.DataFrame({
    "LCG p-value": [res_lcg[t]["p_value"] for t in res_lcg],
    "LCG decisión": [res_lcg[t]["decision"] for t in res_lcg],
    "MT p-value": [res_mt[t]["p_value"] for t in res_mt],
    "MT decisión": [res_mt[t]["decision"] for t in res_mt],
}, index=list(res_lcg.keys()))

print("=== Resultados comparativos (4 tests NIST) ===")
print(df)
