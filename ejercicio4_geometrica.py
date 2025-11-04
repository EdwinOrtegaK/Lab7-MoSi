# ===========================================
# Lab 07 - Ejercicio 4: Geométrica (comparar)
# ===========================================
# Requisitos: numpy, scipy, matplotlib
# pip install numpy==2.1.3 scipy==1.14.1 matplotlib==3.9.2

import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import geom, ks_2samp, chi2_contingency

# -------- Configuración reproducible ----------
N = 50_000         # tamaño de muestra
p = 0.23           # parámetro de la geométrica (scipy: soporte k>=1)
ALPHA = 0.05
SEED = 20251030
rng = np.random.default_rng(SEED)

# -------- Muestra "teórica" con scipy.stats ----------
# SciPy usa parametrización: P(X=k) = (1-p)^(k-1) * p, k>=1
x_theo = geom.rvs(p=p, size=N, random_state=rng)

# -------- Muestra "empírica" por transformada integral ----------
# Si U~U(0,1), entonces X = 1 + floor( log(1-U)/log(1-p) )
u = rng.random(N)                         # U en [0,1)
x_emp = 1 + np.floor(np.log1p(-u) / np.log1p(-p)).astype(int)

# -------- KS de dos muestras (no asume continua aquí) ----------
ks_stat, ks_p = ks_2samp(x_theo, x_emp, alternative='two-sided', method='auto')

# -------- Chi-cuadrado de homogeneidad ----------
# Para estabilidad, categorizamos 1..K y "K+" con K elegido de modo que
# el esperado por celda sea >= 5 en ambas muestras.
def choose_K(p, N, min_expected=5):
    # Queremos P(X > K) * N <= min_expected  ->  (1 - F(K)) * N <= min_expected
    # F(K) = 1 - (1-p)^K  => (1-p)^K * N <= min_expected
    if p == 0: return 1
    K = math.ceil(math.log(min_expected / N) / math.log(1 - p))
    return max(1, K)

K = choose_K(p, N, min_expected=5)
# Conteos 1..K y cola K+
def counts_up_to_K_plus(x, K):
    # bins: 1..K y "K+"
    cnt = np.bincount(np.minimum(x, K+1), minlength=K+2)  # indexa por valor
    # indices: 0 no se usa; 1..K; K+1 es "K+"
    return cnt[1:K+2]

labels = [str(k) for k in range(1, K+1)] + [f"{K}+"]
counts_theo = counts_up_to_K_plus(x_theo, K)
counts_emp  = counts_up_to_K_plus(x_emp,  K)

# Matriz 2x(B): filas = muestras (theo, emp), columnas = categorías
table = np.vstack([counts_theo, counts_emp])

chi2_stat, chi2_p, dof, expected = chi2_contingency(table, correction=False)

# -------- Salidas en consola ----------
print(f"=== Ejercicio 4: Geométrica, p={p}, N={N}, alpha={ALPHA} ===")
print(f"KS (2-sample): stat={ks_stat:.4f}, p={ks_p:.4g} -> "
      f"{'NO rechazo H0 (distribuciones iguales)' if ks_p>=ALPHA else 'Rechazo H0 (distribuciones distintas)'}")

print(f"Chi^2 homogeneidad: stat={chi2_stat:.4f}, dof={dof}, p={chi2_p:.4g} -> "
      f"{'NO rechazo H0 (mismas proporciones por categoría)' if chi2_p>=ALPHA else 'Rechazo H0'}")

print("\nCategorías usadas para Chi^2:", labels)
print("Counts teórica:", counts_theo.tolist())
print("Counts empírica:", counts_emp.tolist())

# -------- Visualización ----------
fig, ax = plt.subplots(1, 2, figsize=(11,4))
# Histograma (frecuencias relativas) para ver superposición
max_show = min(np.max([x_theo.max(), x_emp.max()]), K+5)
bins = np.arange(1, max_show + 2)
ax[0].hist(x_theo, bins=bins, density=True, alpha=0.6, edgecolor='black', label='Teórica (scipy)')
ax[0].hist(x_emp,  bins=bins, density=True, alpha=0.6, edgecolor='black', label='Empírica (transformada)')
ax[0].set_title("Geométrica p={:.2f} - densidades empíricas".format(p))
ax[0].set_xlabel("k"); ax[0].set_ylabel("Frecuencia relativa"); ax[0].legend()

# Barras lado a lado para categorías 1..K y K+
xpos = np.arange(len(labels))
width = 0.4
ax[1].bar(xpos - width/2, counts_theo / N, width, label='Teórica')
ax[1].bar(xpos + width/2, counts_emp  / N, width, label='Empírica')
step = 2
ax[1].set_xticks(xpos[::step])
ax[1].set_xticklabels(labels[::step])
ax[1].set_title(f"Proporciones por categoría (Chi^2, K={K} + cola)")
ax[1].set_ylabel("Proporción"); ax[1].legend()
plt.tight_layout(); plt.show()
