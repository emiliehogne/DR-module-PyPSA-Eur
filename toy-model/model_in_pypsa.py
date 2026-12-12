"""
24-hour toy model in PyPSA: one bus, exogenous prices, load shifting.

Network:
    market  : Generator, marginal_cost = PRICE  -> "buying at the given price"
    demand  : Load, p_set = BASE_DEMAND         -> base load (inelastic)
    dr_down : Generator (sign +1)               -> L_down, acts like extra supply
    dr_up   : Generator (sign -1)               -> L_up, acts like extra consumption

Bus balance (built by PyPSA):  market + dr_down - dr_up = demand
    -> market = D + L_up - L_down, same as the toy models

The shifting rules (model A or B) are added through extra_functionality.
Without them, dr_down would be free energy, so the rules are essential.
"""

import numpy as np
import pandas as pd
import xarray as xr
import pypsa

# =============================================================================
# 1. INPUT DATA
# =============================================================================
PRICE = np.array([
    42, 38, 35, 34, 35, 40, 55, 75, 82, 70, 60, 52,
    48, 45, 47, 52, 65, 85, 95, 88, 72, 60, 52, 46,
], dtype=float)

BASE_DEMAND = np.array([
    40, 36, 34, 33, 34, 38, 52, 68, 72, 62, 56, 54,
    53, 52, 53, 57, 66, 80, 90, 86, 76, 64, 54, 46,
], dtype=float)

DR_INC = 0.20
DR_RED = 0.10
S = 2

MODEL = "A"          # "A" = x_down formulation, "B" = balance formulation

# =============================================================================
# 2. NETWORK
# =============================================================================
n = pypsa.Network()
n.set_snapshots(pd.RangeIndex(len(PRICE), name="snapshot"))

n.add("Bus", "node")
n.add("Load", "demand", bus="node", p_set=BASE_DEMAND)
n.add("Generator", "market", bus="node", p_nom=1e4, marginal_cost=PRICE)

# Caps go in via p_nom = 1 and p_max_pu = cap in MW, so p <= DR_RED * D etc.
n.add("Generator", "dr_down", bus="node", p_nom=1, p_max_pu=DR_RED * BASE_DEMAND,
      marginal_cost=0)
n.add("Generator", "dr_up", bus="node", p_nom=1, p_max_pu=DR_INC * BASE_DEMAND,
      marginal_cost=0, sign=-1)


# =============================================================================
# 3. DR RULES (extra_functionality)
# =============================================================================
def get_dr_variables(n):
    """Pick L_up and L_down out of PyPSA's generator dispatch variable."""
    p = n.model["Generator-p"]                    # dims: (snapshot, name)
    L_up = p.sel(name="dr_up")
    L_down = p.sel(name="dr_down")
    return L_up, L_down


def model_a(n, snapshots):
    """x_down[snapshot, hp] = reduced at hp, recovered at snapshot."""
    m = n.model
    L_up, L_down = get_dr_variables(n)

    hours = np.arange(len(snapshots))
    sn = pd.Index(snapshots, name="snapshot")
    hp = pd.Index(snapshots, name="hp")
    H, HP = np.meshgrid(hours, hours, indexing="ij")
    allowed = (HP != H) & (H - HP <= S) & (HP - H <= S)
    mask = xr.DataArray(allowed, coords=[sn, hp])

    x_down = m.add_variables(lower=0, coords=[sn, hp], name="x_down", mask=mask)

    m.add_constraints(L_up == x_down.sum("hp"), name="dr_recovery")
    m.add_constraints(
        L_down == x_down.sum("snapshot").rename({"hp": "snapshot"}),
        name="dr_total_down",
    )


def model_b(n, snapshots):
    """Running balance DR_act with window constraints."""
    m = n.model
    L_up, L_down = get_dr_variables(n)
    sn = pd.Index(snapshots, name="snapshot")

    DR_act = m.add_variables(coords=[sn], name="DR_act")

    m.add_constraints(
        DR_act == DR_act.shift(snapshot=1) + L_up - L_down, name="dr_balance"
    )
    sum_downs = sum(L_down.shift(snapshot=-k) for k in range(1, S + 1))
    m.add_constraints(sum_downs >= DR_act, name="dr_advanced")
    sum_ups = sum(L_up.shift(snapshot=-k) for k in range(1, S + 1))
    m.add_constraints(sum_ups >= -DR_act, name="dr_delayed")
    m.add_constraints(DR_act.sel(snapshot=sn[-1]) == 0, name="dr_end_balance")


# =============================================================================
# 4. SOLVE
# =============================================================================
extra = model_a if MODEL == "A" else model_b
n.optimize(solver_name="highs", extra_functionality=extra)

# =============================================================================
# 5. RESULTS
# =============================================================================
cost_base = float((PRICE * BASE_DEMAND).sum())
cost_dr = float(n.objective)

res = pd.DataFrame({
    "price": PRICE,
    "base": BASE_DEMAND,
    "L_up": n.generators_t.p["dr_up"].abs().round(2).values,
    "L_down": n.generators_t.p["dr_down"].round(2).values,
    "market": n.generators_t.p["market"].round(2).values,
}, index=n.snapshots)
print(res.to_string())
print(f"\nModel {MODEL}")
print(f"Cost without DR: {cost_base:,.1f} EUR")
print(f"Cost with DR:    {cost_dr:,.1f} EUR")
print(f"Saving:          {cost_base - cost_dr:,.1f} EUR")