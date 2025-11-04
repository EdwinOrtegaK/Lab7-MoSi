# Ejercicio 2: MT19937

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import kstest

# Configuración 
N = 100_000          # tamaño de muestra U(0,1)
SEED = 20251030      # semilla reproducible
ALPHA = 0.05         # nivel de significancia

# Generador MT19937
bitgen = np.random.MT19937(seed=SEED)
rng = np.random.Generator(bitgen)

# Muestra U(0,1)
u = rng.random(N)  # en [0,1)

# Estadísticos
mean = float(np.mean(u))
var  = float(np.var(u, ddof=1))
umin = float(np.min(u))
umax = float(np.max(u))

print(f"=== Ejercicio 2: Mersenne Twister (MT19937) ===")
print(f"N = {N}, seed = {SEED}, alpha = {ALPHA}")
print("[U(0,1)] stats:",
      {"n": N, "mean": mean, "var": var, "min": umin, "max": umax})

# KS contra U(0,1)
ks_stat, ks_p = kstest(u, 'uniform', args=(0, 1))
decision = "NO rechazo H0" if ks_p >= ALPHA else "Rechazo H0"
print(f"[U(0,1)] KS: stat={ks_stat:.4f}, p={ks_p:.4g} -> {decision}")

# Histograma
plt.figure(figsize=(7,4))
plt.hist(u, bins=60, density=True, edgecolor="black", alpha=0.75)
plt.title("U(0,1) generado con MT19937 (Mersenne Twister)")
plt.xlabel("x")
plt.ylabel("Densidad")
plt.tight_layout()
plt.show()
