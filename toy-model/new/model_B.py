"""
Toy model B: running balance formulation (24 h, one node, one appliance).

Follows "Model B: running balance formulation" in the thesis, with two toy
simplifications:
    - one node n and one appliance l, so these indices are dropped
    - exogenous prices p[h] replace the generation term sum_t C_t g_tnh
      (price-taker: shifting load does not change the price)

Variables:
    y_up[h], y_down[h] = upward / downward shift at hour h
    DR_act[h]          = net shifted load at the end of hour h
                         positive -> load advanced (must be reduced later)
                         negative -> load delayed  (must be added later)

Hours are cyclic (h ⊕ k): the hour after 23 is 0.

Constraints (labels from the thesis):
    B_demand:   d[h] = D[h] + y_up[h] - y_down[h]
    B_up/down:  y_up[h] <= DR_INC * D[h],  y_down[h] <= DR_RED * D[h]
    B_balance:  DR_act[h] = DR_act[h-1] + y_up[h] - y_down[h]
    B_advanced: sum_{k=1..S} y_down[h ⊕ k] >=  DR_act[h]
    B_delayed:  sum_{k=1..S} y_up[h ⊕ k]   >= -DR_act[h]
    B_cyclic:   DR_act[|H|] = DR_act[0]      (start level is free)
    B_delay_only / B_adv_only: sign of DR_act, set by MODE
Objective: min sum_h p[h] * d[h] + C * sum_h (y_up[h] + y_down[h])
"""

import numpy as np
import pandas as pd
import xarray as xr
import linopy

# =============================================================================
# 1. INPUT DATA (same as model A)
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
MODE = "both"   # "both", "delay" (l in L^delay) or "adv" (l in L^adv)


# =============================================================================
# 2. MODEL
# =============================================================================
def build(price, demand, S, dr_inc, dr_red, C, mode="both"):
    hours = np.arange(len(price))
    h = pd.Index(hours, name="h")
    p = xr.DataArray(price, coords=[h])
    D = xr.DataArray(demand, coords=[h])

    # B_free, or B_delay_only / B_adv_only as bounds on DR_act
    lower = 0 if mode == "adv" else -np.inf
    upper = 0 if mode == "delay" else np.inf

    m = linopy.Model()
    y_up = m.add_variables(lower=0, coords=[h], name="y_up")
    y_down = m.add_variables(lower=0, coords=[h], name="y_down")
    DR_act = m.add_variables(lower=lower, upper=upper, coords=[h], name="DR_act")

    # B_up, B_down
    m.add_constraints(y_up <= dr_inc * D, name="cap_up")
    m.add_constraints(y_down <= dr_red * D, name="cap_down")

    # B_balance + B_cyclic.
    # roll(h=1) gives the previous hour cyclically, so at the first hour the
    # previous level is DR_act at the last hour. This is DR_act[|H|] = DR_act[0].
    m.add_constraints(DR_act == DR_act.roll(h=1) + y_up - y_down, name="balance")

    # B_advanced / B_delayed: roll(h=-k) gives hour h ⊕ k
    sum_downs = sum(y_down.roll(h=-k) for k in range(1, S + 1))
    m.add_constraints(sum_downs >= DR_act, name="advanced")
    sum_ups = sum(y_up.roll(h=-k) for k in range(1, S + 1))
    m.add_constraints(sum_ups >= -DR_act, name="delayed")

    # Objective: sum p * (D + y_up - y_down) + C * (y_up + y_down).
    # linopy does not accept constants in the objective, so p*D is left out here
    # and added back when reporting the cost. The optimum is the same.
    m.add_objective((p * (y_up - y_down) + C * (y_up + y_down)).sum())
    return m


def solve(price, demand, S, dr_inc, dr_red, C, mode="both"):
    m = build(price, demand, S, dr_inc, dr_red, C, mode)
    m.solve(solver_name="highs", output_flag=False)
    up = np.clip(m.variables["y_up"].solution.values, 0, None)
    down = np.clip(m.variables["y_down"].solution.values, 0, None)
    act = m.variables["DR_act"].solution.values
    return {"model": m, "up": up, "down": down, "act": act,
            "saving": -m.objective.value}      # objective = DR cost - saving


# =============================================================================
# 3. RUN, RESULTS AND CHECKS
# =============================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    r = solve(PRICE, BASE_DEMAND, S, DR_INC, DR_RED, C, MODE)
    up, down, act = r["up"], r["down"], r["act"]
    d_new = BASE_DEMAND + up - down

    cost_base = float((PRICE * BASE_DEMAND).sum())
    cost_energy = float((PRICE * d_new).sum())
    cost_shift = float(C * (up + down).sum())
    cost_dr = cost_energy + cost_shift

    res = pd.DataFrame({
        "price": PRICE, "base": BASE_DEMAND,
        "y_up": (up + 0.0).round(2), "y_down": (down + 0.0).round(2),
        "DR_act": (act + 0.0).round(2), "demand_DR": d_new.round(2),
    }, index=pd.Index(HOURS, name="hour"))
    print(res.to_string())
    print(f"\nMODE = {MODE}, S = {S}, C = {C}")
    print(f"Cost without DR: {cost_base:,.1f} EUR")
    print(f"Cost with DR:    {cost_dr:,.1f} EUR  (energy {cost_energy:,.1f} + DR cost {cost_shift:,.1f})")
    print(f"Saving:          {cost_base - cost_dr:,.1f} EUR ({(cost_base - cost_dr) / cost_base:.2%})")

    tol = 1e-6
    n = len(HOURS)
    print("\n--- Sanity checks ---")
    eb = abs(up.sum() - down.sum())
    print(f"[{'OK' if eb < tol else 'FAIL'}] Energy balance: sum up = {up.sum():.2f}, "
          f"sum down = {down.sum():.2f}")
    start = act[0] - up[0] + down[0]
    print(f"[{'OK' if abs(act[-1] - start) < tol else 'FAIL'}] Cyclic: "
          f"DR_act[end] = {act[-1]:.2f}, DR_act[0] = {start:.2f}")
    cap_ok = (up <= DR_INC * BASE_DEMAND + tol).all() and (down <= DR_RED * BASE_DEMAND + tol).all()
    print(f"[{'OK' if cap_ok else 'FAIL'}] Caps respected")
    print(f"     up cap binding in hours:   {HOURS[np.isclose(up, DR_INC * BASE_DEMAND)].tolist()}")
    print(f"     down cap binding in hours: {HOURS[np.isclose(down, DR_RED * BASE_DEMAND)].tolist()}")
    win_ok = True
    for t in HOURS:
        nxt = [(t + k) % n for k in range(1, S + 1)]
        if act[t] > tol and down[nxt].sum() < act[t] - tol:
            win_ok = False
        if act[t] < -tol and up[nxt].sum() < -act[t] - tol:
            win_ok = False
    print(f"[{'OK' if win_ok else 'FAIL'}] Window: every balance is cleared within {S} hours")
    if MODE == "delay":
        print(f"[{'OK' if (act <= tol).all() else 'FAIL'}] Delay only: DR_act <= 0 in all hours")
    elif MODE == "adv":
        print(f"[{'OK' if (act >= -tol).all() else 'FAIL'}] Advance only: DR_act >= 0 in all hours")
    both = HOURS[(up > tol) & (down > tol)]
    print(f"[INFO] Hours with both up and down: {both.tolist()}")

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.step(HOURS, BASE_DEMAND, where="mid", color="grey", ls="--", label="Base demand")
    ax1.step(HOURS, d_new, where="mid", color="tab:blue", lw=2, label="Demand with DR")
    ax1.bar(HOURS, up, color="tab:green", alpha=0.5, label="Upward shift")
    ax1.bar(HOURS, -down, color="tab:red", alpha=0.5, label="Downward shift")
    ax1.plot(HOURS, act, color="purple", marker="s", ms=3, lw=1, label="DR_act (balance)")
    ax1.axhline(0, color="black", lw=0.5)
    ax1.set_xlabel("Hour")
    ax1.set_ylabel("MWh")
    ax1.set_xticks(HOURS)
    ax2 = ax1.twinx()
    ax2.plot(HOURS, PRICE, color="tab:orange", marker="o", ms=3, label="Price")
    ax2.set_ylabel("EUR/MWh")
    l1, l2 = ax1.get_legend_handles_labels(), ax2.get_legend_handles_labels()
    ax1.legend(l1[0] + l2[0], l1[1] + l2[1], loc="upper left", fontsize=8)
    ax1.set_title(f"Toy model B (running balance, cyclic): S={S}, MODE={MODE}, C={C}, "
                  f"DR_inc={DR_INC:.0%}, DR_red={DR_RED:.0%}")
    fig.tight_layout()
    fig.savefig(f"model_B_{MODE}.png", dpi=150)
    print(f"\nPlot saved to model_B_{MODE}.png")