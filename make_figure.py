#!/usr/bin/env python3
"""Figure 1 of the paper: (a) toy chemostat branches, (b) replicator soup."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import evocative_checks as ec

BLUE, GRAY, INK, MUTED, GRID = "#257de0", "#8a8a8a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.45), gridspec_kw={"wspace": 0.45})

# (a) toy chemostat: X = {f, a}, f.y = y, a.y = a, food = f
a = np.zeros((2, 2, 2))
a[0, 0, 0] = a[0, 1, 1] = a[1, 0, 1] = a[1, 1, 1] = 1.0
phi = np.array([1.0, 0.0])
lam = np.linspace(0.0, 1.0, 401)
stable = np.where(lam < 0.5, (1 - 2 * lam) / (1 - lam), 0.0)
ax1.plot(lam[lam <= 0.5], np.zeros((lam <= 0.5).sum()), color=GRAY, lw=1.4, ls=(0, (4, 3)), zorder=2)
ax1.plot(lam, stable, color=BLUE, lw=2.0, solid_capstyle="round", zorder=3)
pts = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.6, 0.75, 0.9])
sim = [ec.find_prob_fixed_point(a, phi, l, np.array([0.999, 0.001]), iters=20000)[0][1] for l in pts]
ax1.plot(pts, sim, "o", ms=4.6, mfc=BLUE, mec="white", mew=1.2, zorder=4)
ax1.axvline(0.5, color=GRID, lw=0.8, zorder=1)
ax1.annotate("replicator persists (stable)\n" r"share $=(1-2\lambda)/(1-\lambda)$", xy=(0.2, 0.75), xytext=(0.545, 0.80),
             color=INK, fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=4))
ax1.annotate("food only\n(unstable)", xy=(0.14, 0.0), xytext=(0.03, 0.20), color=INK, fontsize=7.5, va="center",
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=3))
ax1.annotate(r"washout for $\lambda\geq\frac{1}{2}$:" "\nfood only (stable)", xy=(0.75, 0.0), xytext=(0.6, 0.28), color=INK,
             fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=5))
ax1.set_xlim(0, 1)
ax1.set_ylim(-0.04, 1.04)
ax1.set_xlabel(r"food fraction $\lambda$")
ax1.set_ylabel("stationary share of replicator")
ax1.set_title("(a) Toy chemostat: two stationary states", loc="left", fontsize=8.5, color=INK)
ax1.grid(axis="y", color=GRID, lw=0.6)
ax1.set_axisbelow(True)

# (b) replicator soup from the recursion theorem
hist = np.array(ec.soup_experiment())
ax2.plot(hist[:, 0], hist[:, 1], color=BLUE, lw=2.0, solid_capstyle="round", solid_joinstyle="round")
ax2.plot(hist[-1, 0], hist[-1, 1], "o", ms=4.6, mfc=BLUE, mec="white", mew=1.2)
ax2.text(hist[-1, 0] - 4, hist[-1, 1] - 0.07, f"{hist[-1, 1]:.2f}", color=INK, fontsize=7.5, ha="right", va="top")
ax2.text(hist[0, 0] + 5, hist[0, 1] - 0.02, f"{hist[0, 1]:.2f} (random payloads)", color=INK, fontsize=7.5, va="top")
ax2.set_xlim(0, hist[-1, 0] * 1.02)
ax2.set_ylim(0, 1.04)
ax2.set_xlabel("generations (interactions per individual)")
ax2.set_ylabel("mean viability")
ax2.set_title(r"(b) Soup of replicators $e_D$ under selection", loc="left", fontsize=8.5, color=INK)
ax2.grid(axis="y", color=GRID, lw=0.6)
ax2.set_axisbelow(True)

fig.savefig("fig_chemostat_soup.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig("fig_chemostat_soup.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
print("toy sim points:", np.round(sim, 4))
print("soup history first/last:", hist[0], hist[-1])
