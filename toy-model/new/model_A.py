"""
Toy model A: explicit pairing formulation (24 h, one node, one appliance).

Follows "Model A: explicit pairing formulation" in the thesis, with two toy
simplifications:
    - one node n and one appliance l, so these indices are dropped
    - exogenous prices p[h] replace the generation term sum_t C_t g_tnh
      (price-taker: shifting load does not change the price)

Index convention:
    x_down[h, hp] = load REDUCED at hour hp (h'), RECOVERED at hour h

Window (cyclic, as in the thesis):
    W_h = {h ⊖ k : k = 1..S} ∪ {h ⊕ k : k = 1..S}
    h ⊕ k / h ⊖ k count around the end of the horizon (hour after 23 is 0)

Constraints:
    demand:     d[h]      = D[h] + y_up[h] - y_down[h]
    caps:       y_up[h]   <= DR_INC * D[h],   y_down[h] <= DR_RED * D[h]
    recovery:   y_up[h]   = sum_{hp in W_h} x_down[h, hp]
    reduction:  y_down[h] = sum_{hp : h in W_hp} x_down[hp, h]
Objective: min sum_h p[h] * d[h] + C * sum_h (y_up[h] + y_down[h])
"""

import numpy as np
import pandas as pd
import xarray as xr
import linopy

# =============================================================================
# 1. INPUT DATA
# =============================================================================
HOURS = np.arange(24)

# Price curve [EUR/MWh]: stands in for the marginal generation cost C_t
PRICE = np.array([
    42, 38, 35, 34, 35, 40,     # 00-05 night
    55, 75, 82, 70, 60, 52,     # 06-11 morning peak
    48, 45, 47, 52, 65, 85,     # 12-17 midday dip, rising
    95, 88, 72, 60, 52, 46,     # 18-23 evening peak
], dtype=float)

# Base residential demand for the appliance [MWh/h]
BASE_DEMAND = np.array([
    40, 36, 34, 33, 34, 38,
    52, 68, 72, 62, 56, 54,
    53, 52, 53, 57, 66, 80,
    90, 86, 76, 64, 54, 46,
], dtype=float)

DR_INC = 0.20   # DR^inc as share of base demand
DR_RED = 0.20   # DR^red as share of base demand
S = 2           # S_l: max shift time in hours
C = 0.00        # DR cost per MWh, applied to both upward and downward shifts


# =============================================================================
# 2. MODEL
# =============================================================================
def window(n_hours, S):
    """allowed[h, hp] = True if hp is in W_h (cyclic distance 1..S in either direction)."""
    hours = np.arange(n_hours)
    H, HP = np.meshgrid(hours, hours, indexing="ij")
    before = (H - HP) % n_hours          # hp = h ⊖ k  ->  k = (h - hp) mod |H|
    after = (HP - H) % n_hours           # hp = h ⊕ k  ->  k = (hp - h) mod |H|
    return ((before >= 1) & (before <= S)) | ((after >= 1) & (after <= S))


def build(price, demand, S, dr_inc, dr_red, C):
    hours = np.arange(len(price))
    h = pd.Index(hours, name="h")        # recovery hour (first index)
    hp = pd.Index(hours, name="hp")      # reduction hour (second index, h')
    p = xr.DataArray(price, coords=[h])
    D = xr.DataArray(demand, coords=[h])
    mask = xr.DataArray(window(len(hours), S), coords=[h, hp])

    m = linopy.Model()
    x_down = m.add_variables(lower=0, coords=[h, hp], name="x_down", mask=mask)
    y_up = m.add_variables(lower=0, coords=[h], name="y_up")
    y_down = m.add_variables(lower=0, coords=[h], name="y_down")

    # Caps
    m.add_constraints(y_up <= dr_inc * D, name="cap_up")
    m.add_constraints(y_down <= dr_red * D, name="cap_down")

    # Recovery: increase at h = everything recovered at h
    m.add_constraints(y_up == x_down.sum("hp"), name="recovery")

    # Reduction: decrease at h = everything reduced at h (h is the SECOND index)
    m.add_constraints(y_down == x_down.sum("h").rename({"hp": "h"}), name="reduction")

    # Objective: sum p * (D + y_up - y_down) + C * (y_up + y_down).
    # linopy does not accept constants in the objective, so p*D is left out here
    # and added back when reporting the cost. The optimum is the same.
    m.add_objective((p * (y_up - y_down) + C * (y_up + y_down)).sum())
    return m


def solve(price, demand, S, dr_inc, dr_red, C):
    m = build(price, demand, S, dr_inc, dr_red, C)
    m.solve(solver_name="highs", output_flag=False)
    up = np.clip(m.variables["y_up"].solution.values, 0, None)
    down = np.clip(m.variables["y_down"].solution.values, 0, None)
    xd = m.variables["x_down"].solution.fillna(0).values
    return {"model": m, "up": up, "down": down, "x_down": xd,
            "saving": -m.objective.value}      # objective = DR cost - saving


# =============================================================================
# 3. RUN, RESULTS AND CHECKS
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Times New Roman"   # all text in the plots
    plt.rcParams["mathtext.fontset"] = "stix"         # Times-like font for maths, e.g. $S$
    plt.rcParams["font.size"] = 20                    # double the default size (10)

    r = solve(PRICE, BASE_DEMAND, S, DR_INC, DR_RED, C)
    up, down, xd = r["up"], r["down"], r["x_down"]
    d_new = BASE_DEMAND + up - down

    cost_base = float((PRICE * BASE_DEMAND).sum())
    cost_energy = float((PRICE * d_new).sum())
    cost_shift = float(C * (up + down).sum())
    cost_dr = cost_energy + cost_shift

    res = pd.DataFrame({
        "price": PRICE, "base": BASE_DEMAND, "y_up": (up + 0.0).round(2),
        "y_down": (down + 0.0).round(2), "demand_DR": d_new.round(2),
    }, index=pd.Index(HOURS, name="hour"))
    print(res.to_string())
    print(f"\nS = {S}, C = {C}")
    print(f"Cost without DR: {cost_base:,.1f} EUR")
    print(f"Cost with DR:    {cost_dr:,.1f} EUR  (energy {cost_energy:,.1f} + DR cost {cost_shift:,.1f})")
    print(f"Saving:          {cost_base - cost_dr:,.1f} EUR ({(cost_base - cost_dr) / cost_base:.2%})")

    tol = 1e-6
    allowed = window(len(HOURS), S)
    print("\n--- Sanity checks ---")
    eb = abs(up.sum() - down.sum())
    print(f"[{'OK' if eb < tol else 'FAIL'}] Energy balance: sum up = {up.sum():.2f}, "
          f"sum down = {down.sum():.2f}")
    outside = xd[~allowed].sum()
    print(f"[{'OK' if outside < tol else 'FAIL'}] Window: flow outside window = {outside:.2e}")
    cap_ok = (up <= DR_INC * BASE_DEMAND + tol).all() and (down <= DR_RED * BASE_DEMAND + tol).all()
    print(f"[{'OK' if cap_ok else 'FAIL'}] Caps respected")
    print(f"     up cap binding in hours:   {HOURS[np.isclose(up, DR_INC * BASE_DEMAND)].tolist()}")
    print(f"     down cap binding in hours: {HOURS[np.isclose(down, DR_RED * BASE_DEMAND)].tolist()}")

    # Every individual shift should move load to a cheaper hour (by more than 2C)
    flows = [(int(i), int(j), xd[i, j]) for i, j in zip(*np.nonzero(xd > tol))]
    bad = [f for f in flows if PRICE[f[0]] + 2 * C > PRICE[f[1]] + tol]
    print(f"[{'OK' if not bad else 'FAIL'}] Direction: {len(flows)} shifts, "
          f"{len(bad)} not worth their DR cost")
    both = HOURS[(up > tol) & (down > tol)]
    print(f"[INFO] Hours with both up and down: {both.tolist()}")

    print("\n--- Individual shifts (reduced at -> recovered at) ---")
    n = len(HOURS)
    for i, j, v in sorted(flows, key=lambda f: f[1]):
        kind = "delay" if 1 <= (i - j) % n <= S else "advance"
        wrap = "  (across end of horizon)" if abs(i - j) > S else ""
        print(f"  hour {j:2d} -> hour {i:2d}: {v:6.2f} MWh  ({kind}, "
              f"price {PRICE[j]:.0f} -> {PRICE[i]:.0f}){wrap}")

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.step(HOURS, BASE_DEMAND, where="mid", color="grey", ls="--", label="Base demand")
    ax1.step(HOURS, d_new, where="mid", color="tab:blue", lw=2, label="Demand with DR")
    ax1.bar(HOURS, up, color="tab:green", alpha=0.5, label="Upward shift")
    ax1.bar(HOURS, -down, color="tab:red", alpha=0.5, label="Downward shift")
    ax1.axhline(0, color="black", lw=0.5)
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("MWh")
    ax1.set_xticks(HOURS)
    ax2 = ax1.twinx()
    ax2.plot(HOURS, PRICE, color="tab:orange", marker="o", ms=3, label="Price")
    ax2.set_ylabel("EUR/MWh")
    l1, l2 = ax1.get_legend_handles_labels(), ax2.get_legend_handles_labels()
    ax1.legend(l1[0] + l2[0], l1[1] + l2[1], loc="upper left", fontsize=16)
    ax1.set_title(f"Toy model A (pairing, cyclic): S={S}, C={C}, "
                  f"DR_inc={DR_INC:.0%}, DR_red={DR_RED:.0%}")
    fig.tight_layout()
    fig.savefig("model_A.png", dpi=150)
    print("\nPlot saved to model_A.png")

    # =========================================================================
    # 4. SHIFT DISTANCE
    # =========================================================================
    # Groups the shifts by distance k (recovery hour minus reduction hour).
    #   k > 0 -> delayed by k hours, k < 0 -> advanced by |k| hours.
    # Hours are cyclic, so "k hours later" than hour 23 is hour k - 1 (% n).
    # For each k we find, per hour, how much load was reduced and how much was recovered.
    distances = list(range(1, S + 1)) + list(range(-1, -S - 1, -1))   # 1..S, then -1..-S

    reduced = {}      # reduced[k][hp]  = load removed at hp that comes back k hours later
    recovered = {}    # recovered[k][h] = load consumed at h that was removed k hours earlier
    for k in distances:
        reduced[k] = np.zeros(n)
        recovered[k] = np.zeros(n)
        for t in HOURS:
            reduced[k][t] = xd[(t + k) % n, t]       # recovered at t + k
            recovered[k][t] = xd[t, (t - k) % n]     # reduced at t - k

    # Keep only distances that are actually used (so the legend has no empty entries)
    used = [k for k in distances if reduced[k].sum() > tol]

    def label(k):
        return f"Delayed {k} h" if k > 0 else f"Advanced {-k} h"

    def colour(k):
        # Delayed = blues, advanced = reds. Longer shift = darker shade.
        if k > 0:
            return plt.get_cmap("Blues")(0.4 + 0.5 * (k - 1) / max(S - 1, 1))
        return plt.get_cmap("Reds")(0.4 + 0.5 * (-k - 1) / max(S - 1, 1))

    # Summary table: daily totals per distance
    summary_k = pd.DataFrame({
        "reduced [MWh]": [reduced[k].sum() for k in distances],
        "recovered [MWh]": [recovered[k].sum() for k in distances],
    }, index=[label(k) for k in distances])
    summary_k.loc["Total"] = summary_k.sum()
    print("\n--- Shifts by distance ---")
    print(summary_k.round(2).to_string())

    # Check: all reduced load (summed over k) equals the upward shift from the model
    total_red = summary_k.loc["Total", "reduced [MWh]"]
    ok = abs(total_red - up.sum()) < tol
    print(f"[{'OK' if ok else 'FAIL'}] Total reduced = total recovered: "
          f"{total_red:.2f} vs {up.sum():.2f}")

    # Figure: price, demand, shifted load by distance
    fig, (ax_p, ax_d, ax_s) = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                                           gridspec_kw={"height_ratios": [1, 1.5, 2]})

    # Top: price curve
    ax_p.plot(HOURS, PRICE, color="tab:orange", marker="o", ms=3)
    ax_p.set_ylabel("Price\n[EUR/MWh]")       # two lines, so the label fits the small panel

    # Middle: base demand and demand with DR (same step style as the plot above)
    ax_d.step(HOURS, BASE_DEMAND, where="mid", color="grey", ls="--", label="Base demand")
    ax_d.step(HOURS, d_new, where="mid", color="tab:blue", lw=2, label="Demand with DR")
    ax_d.set_ylabel("Demand\n[MWh]")
    ax_d.legend(loc="upper left", fontsize=16)

    # Bottom: stacked bars, recovered above zero and reduced below zero, one colour per k
    bottom_up = np.zeros(n)                    # where the next positive bar starts
    bottom_down = np.zeros(n)                  # where the next negative bar starts
    for k in used:
        ax_s.bar(HOURS, recovered[k], bottom=bottom_up, color=colour(k), label=label(k))
        ax_s.bar(HOURS, -reduced[k], bottom=bottom_down, color=colour(k))
        bottom_up += recovered[k]
        bottom_down -= reduced[k]
    ax_s.axhline(0, color="black", lw=0.8)
    # 15 % space above and below the tallest bars, so no bar touches the frame
    ax_s.set_ylim(1.15 * bottom_down.min(), 1.15 * bottom_up.max())

    ax_s.text(-0.5, 0.95 * bottom_up.max(), "recovered (load added)", fontsize=16, va="top")
    ax_s.text(-0.5, 0.95 * bottom_down.min(), "reduced (load removed)", fontsize=16, va="bottom")

    ax_s.set_ylabel("Shifted load\n[MWh]")
    ax_s.set_xlabel("Hour")
    ax_s.set_xticks(HOURS)
    # Legend below the plot, so it does not cover any bars
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=16,
                ncol=max(len(used), 1))
    fig.align_ylabels()                       # line up the y-axis labels of the three panels
    fig.tight_layout()
    fig.savefig("dr_shift_distance_A.png", dpi=150, bbox_inches="tight")
    print("Plot saved to dr_shift_distance_A.png")