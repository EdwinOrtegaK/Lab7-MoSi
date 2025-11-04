# =========================
# Lab 07 - Ejercicio 1: LCG
# =========================
# Requisitos: numpy, scipy, matplotlib
# pip install numpy scipy matplotlib

import math
import numpy as np
from dataclasses import dataclass
from typing import Iterable, Tuple, List
import matplotlib.pyplot as plt
from scipy.stats import kstest, chisquare

# LCG
@dataclass
class LCG:
    m: int
    a: int
    c: int
    seed: int

    def __post_init__(self):
        self.state = self.seed % self.m
        if self.m <= 0:
            raise ValueError("m must be positive")
        if not (0 <= self.a < self.m and 0 <= self.c < self.m):
            raise ValueError("a and c must satisfy 0 <= a,c < m")

    def next_int(self) -> int:
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def rand_uint(self, n: int) -> np.ndarray:
        """n enteros en [0, m-1]."""
        out = np.empty(n, dtype=np.uint64)
        for i in range(n):
            out[i] = self.next_int()
        return out

    def rand_uniform01(self, n: int) -> np.ndarray:
        """n flotantes en [0,1). Usa división por m (cast a float)."""
        r = self.rand_uint(n).astype(np.float64)
        return r / float(self.m)

# Uniforme continua U(0,1)
def sample_uniform01(lcg: LCG, n: int) -> np.ndarray:
    return lcg.rand_uniform01(n)

# Uniforme finita (discreta) sin sesgo
def sample_discrete_uniform(values: List, lcg: LCG, n: int) -> List:
    """
    Genera n valores uniformes sobre 'values' SIN sesgo de módulo.
    Estrategia: rechazo. Tomar un entero U~Unif{0,...,m-1}.
    Aceptar si U < floor(m/k)*k, donde k=len(values). Mapear idx = U % k.
    """
    k = len(values)
    if k <= 0:
        raise ValueError("values must be non-empty")
    m = lcg.m
    limit = (m // k) * k  # mayor múltiplo de k por debajo de m
    out = []
    while len(out) < n:
        u = lcg.next_int()
        if u < limit:
            idx = int(u % k)
            out.append(values[idx])
    return out

# Métricas y pruebas
def summary_stats(x: np.ndarray) -> dict:
    return {
        "n": x.size,
        "mean": float(np.mean(x)),
        "var": float(np.var(x, ddof=1)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }

def ks_test_uniform01(x: np.ndarray) -> Tuple[float, float]:
    """KS contra U(0,1). Retorna (statistic, pvalue)."""
    return kstest(x, 'uniform', args=(0,1))

def chisq_test_discrete_uniform(counts: np.ndarray) -> Tuple[float, float]:
    """
    Chi-cuadrado para uniformidad discreta.
    'counts' = frecuencias observadas por categoría.
    H0: todas equiprobables => esperados iguales.
    """
    k = len(counts)
    expected = np.full(k, counts.sum()/k, dtype=np.float64)
    chi2, p = chisquare(counts, f_exp=expected)
    return chi2, p

# Visualización
def plot_hist_uniform01(samples: np.ndarray, bins: int = 50, title: str = ""):
    plt.figure(figsize=(7,4))
    plt.hist(samples, bins=bins, density=True, edgecolor='black', alpha=0.75)
    plt.xlabel("x")
    plt.ylabel("Densidad")
    plt.title(title if title else "Histograma U(0,1) (LCG)")
    plt.tight_layout()

def plot_counts_discrete(labels: List, counts: np.ndarray, title: str = ""):
    plt.figure(figsize=(7,4))
    xs = np.arange(len(labels))
    plt.bar(xs, counts, edgecolor='black', alpha=0.8)
    plt.xticks(xs, labels, rotation=0)
    plt.ylabel("Frecuencia")
    plt.title(title if title else "Uniforme discreta (LCG)")
    plt.tight_layout()

# Demo reproducible
def run_demo():
    # Configuración experimental
    N_cont = 100_000  # tamaño muestra continua (U(0,1))
    N_disc = 20_000   # tamaño muestra discreta
    discrete_values = list(range(1, 11))  # {1,...,10}

    # Dos conjuntos de parámetros
    params_list = [
        dict(name="Set A (2^32, a=1664525, c=1013904223)",
             m=2**32, a=1664525, c=1013904223, seed=123456789),
        dict(name="Set B (m=2^31-1, a=16807, c=0) Park–Miller",
             m=2_147_483_647, a=16807, c=0, seed=987654321 % (2_147_483_647-1) + 1),
    ]

    alpha = 0.05
    print(f"\n=== Evaluación LCG (alpha={alpha}) ===")

    for cfg in params_list:
        print(f"\n--- {cfg['name']} ---")
        lcg = LCG(cfg['m'], cfg['a'], cfg['c'], cfg['seed'])

        # U(0,1)
        u = sample_uniform01(lcg, N_cont)
        stats = summary_stats(u)
        ks_stat, ks_p = ks_test_uniform01(u)
        print("[U(0,1)] stats:", stats)
        print(f"[U(0,1)] KS: stat={ks_stat:.4f}, p={ks_p:.4g} -> ",
              "NO rechazo H0" if ks_p >= alpha else "Rechazo H0")

        plot_hist_uniform01(u, bins=60, title=f"U(0,1) - {cfg['name']}")

        # Uniforme finita (discreta)
        disc = sample_discrete_uniform(discrete_values, lcg, N_disc)
        disc = np.array(disc)
        # Conteos por categoría
        labels = [str(v) for v in discrete_values]
        counts = np.array([(disc == v).sum() for v in discrete_values], dtype=int)
        chi2, p = chisq_test_discrete_uniform(counts)
        print("[Discreta] counts:", dict(zip(labels, counts.tolist())))
        print(f"[Discreta] Chi^2: stat={chi2:.4f}, p={p:.4g} -> ",
              "NO rechazo H0" if p >= alpha else "Rechazo H0")

        plot_counts_discrete(labels, counts, title=f"Uniforme discreta {labels} - {cfg['name']}")

    plt.show()

if __name__ == "__main__":
    run_demo()
