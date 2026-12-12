"""
Compare toy model A (pairing) and toy model B (running balance).

Both follow the thesis formulations: cyclic over the horizon, DR cost C on
both up and down shifts, one node, one appliance, exogenous prices.
Model A in the thesis has no delay-only / advance-only restriction, so
model B is run with MODE="both" here to compare like with like.

Part 1: the base case from model_A.py / model_B.py, side by side,
        saved as a results table (reference_results.csv).
Part 2: edge cases where the outcome is known in advance (edge_case_results.csv).
Part 3: many random cases. For each case we record
    - cost saving (objective value) of A and B
    - cross-check: can B's up/down profile be built from pairs within S?
    - cross-check: can A reproduce B's hourly demand profile?
    - number of variables and constraints
    - solve time

Run from the folder that holds model_A.py and model_B.py.
"""

import time
import logging
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Times New Roman"   # all text in the plots
plt.rcParams["mathtext.fontset"] = "stix"         # Times-like font for maths, e.g. $S$
plt.rcParams["font.size"] = 20                    # double the default size (10)

import model_A as A
import model_B as B

logging.disable(logging.WARNING)      # hide linopy/HiGHS info messages

# =============================================================================
# SETTINGS
# =============================================================================
N_CASES = 200
N_HOURS = 24                           # use e.g. 168 for more meaningful solve times
SEED = 0                               # same seed -> same random cases every run
S_OPTIONS = [1, 2, 3, 4, 5, 6]         # shift times to draw from
CAP_OPTIONS = [0.1, 0.2, 0.3]          # DR_INC and DR_RED to draw from
C_OPTIONS = [0.0, 0.05, 1.0, 5.0]      # DR cost per MWh shifted
TOL = 1e-4                             # tolerance when comparing savings


def timed_solve(build, *args):
    m = build(*args)
    t0 = time.perf_counter()
    m.solve(solver_name="highs", output_flag=False)
    return m, time.perf_counter() - t0


def b_feasible_in_a(price, demand, S, dr_inc, dr_red, up_b, down_b):
    """MWh of B's up/down profile that can NOT be built from pairs in A's window."""
    m = A.build(price, demand, S, dr_inc, dr_red, 0.0)
    h = pd.Index(np.arange(len(price)), name="h")
    s_up = m.add_variables(lower=0, coords=[h], name="s_up")
    s_down = m.add_variables(lower=0, coords=[h], name="s_down")
    m.add_constraints(m.variables["y_up"] + s_up == xr.DataArray(up_b, coords=[h]), name="fix_up")
    m.add_constraints(m.variables["y_down"] + s_down == xr.DataArray(down_b, coords=[h]), name="fix_down")
    m.objective = (s_up + s_down).sum()
    m.solve(solver_name="highs", output_flag=False)
    return m.objective.value


def b_demand_in_a(price, demand, S, dr_inc, dr_red, up_b, down_b):
    """MWh of B's hourly demand change (up - down) that A can NOT reproduce.

    Weaker than b_feasible_in_a: only the demand profile has to match, not the
    exact up and down amounts. With C = 0, B can have up and down in the same
    hour at no cost, which A cannot copy exactly (no flow from an hour to
    itself), but A can still reach the same demand profile.
    """
    m = A.build(price, demand, S, dr_inc, dr_red, 0.0)
    h = pd.Index(np.arange(len(price)), name="h")
    s_pos = m.add_variables(lower=0, coords=[h], name="s_pos")
    s_neg = m.add_variables(lower=0, coords=[h], name="s_neg")
    net_b = xr.DataArray(up_b - down_b, coords=[h])
    m.add_constraints(m.variables["y_up"] - m.variables["y_down"] + s_pos - s_neg == net_b,
                      name="fix_net")
    m.objective = (s_pos + s_neg).sum()
    m.solve(solver_name="highs", output_flag=False)
    return m.objective.value


# =============================================================================
# PART 1: BASE CASE
# =============================================================================
args = (A.PRICE, A.BASE_DEMAND, A.S, A.DR_INC, A.DR_RED, A.C)
ra = A.solve(*args)
rb = B.solve(*args, "both")
print("=== Base case (same inputs as model_A.py / model_B.py) ===")
print(f"S = {A.S}, C = {A.C}, DR_inc = {A.DR_INC:.0%}, DR_red = {A.DR_RED:.0%}")
base = pd.DataFrame({
    "price": A.PRICE,
    "up_A": ra["up"].round(2), "down_A": ra["down"].round(2),
    "up_B": rb["up"].round(2), "down_B": rb["down"].round(2),
    "net_diff": (ra["up"] - ra["down"] - rb["up"] + rb["down"]).round(2),
}, index=pd.Index(A.HOURS, name="hour"))
print(base.to_string())
print(f"\nSaving A: {ra['saving']:,.2f} EUR")
print(f"Saving B: {rb['saving']:,.2f} EUR")
print(f"Same saving: {abs(ra['saving'] - rb['saving']) < TOL}")
print(f"Same hourly demand profile: {np.allclose(base['net_diff'], 0, atol=1e-4)}")
gap = b_demand_in_a(*args[:5], rb["up"], rb["down"])
print(f"[{'OK' if gap < TOL else 'FAIL'}] A can reproduce B's demand profile "
      f"(gap {gap:.2e} MWh)")

# Results table. Saving = cost without DR - (energy cost + DR cost) = -objective
cost_base = float((A.PRICE * A.BASE_DEMAND).sum())     # cost without DR, same for both models
ref = pd.DataFrame({
    "Cost without DR [EUR]": [cost_base, cost_base],
    "Cost with DR [EUR]": [cost_base - ra["saving"], cost_base - rb["saving"]],
    "Saving [EUR]": [ra["saving"], rb["saving"]],
    "Saving [%]": [100 * ra["saving"] / cost_base, 100 * rb["saving"] / cost_base],
}, index=pd.Index(["Model A", "Model B"], name="Model"))
print()
print(ref.round(2).to_string())
ref.round(2).to_csv("reference_results.csv")
print("Reference results saved to reference_results.csv")

# =============================================================================
# PART 2: EDGE CASES
# =============================================================================
# Cases where we know the answer (or its direction) before solving.
# All cases use the base-case demand. "expected" is a hand-calculated saving
# (None if it cannot be calculated by hand). Hours are cyclic: hour 23 can
# also shift load forward to hours 0 and 1.
D0 = A.BASE_DEMAND
flat = np.full(N_HOURS, 50.0)

spike_mid = flat.copy()
spike_mid[12] = 150.0                  # one expensive hour in the middle of the day
spike_end = flat.copy()
spike_end[23] = 150.0                  # one expensive hour at the end of the day
spike_end[0] = 30.0                    # and a cheap hour right after midnight

# Each row: name, price, S, DR_inc, DR_red, C, expected saving
edge_cases = [
    # 1. No price differences -> nothing to gain
    ("1 Flat price", flat, 2, 0.2, 0.2, 0.0, 0.0),
    # 2. DR switched off -> same as the case without DR
    ("2 DR off", A.PRICE, 2, 0.0, 0.0, 0.0, 0.0),
    # 3. Reduce 20 % of demand in hour 12, recover it at 50 instead of 150 EUR/MWh
    ("3 Spike mid-day", spike_mid, 2, 0.2, 0.2, 0.0, 0.2 * D0[12] * (150 - 50)),
    # 4. Spike at hour 23 and cheap hour 0: load should cross midnight to hour 0.
    #    Hour 0 can take 20 % of its demand at 30 EUR/MWh, the rest goes to a 50 EUR/MWh hour.
    #    Small DR cost (0.05 in each direction), so one direct shift beats a chain of two.
    ("4 Across midnight", spike_end, 2, 0.2, 0.2, 0.05,
     0.2 * D0[0] * (150 - 30) + (0.2 * D0[23] - 0.2 * D0[0]) * (150 - 50)
     - 0.05 * 2 * 0.2 * D0[23]),
    # 5. Price rises all day -> advanced within the day, delayed only across midnight
    ("5 Increasing price", np.linspace(20, 100, N_HOURS), 2, 0.2, 0.2, 0.0, None),
    # 6. Price falls all day -> delayed within the day, advanced only across midnight
    ("6 Decreasing price", np.linspace(100, 20, N_HOURS), 2, 0.2, 0.2, 0.0, None),
    # 7. Up and down caps differ
    ("7 Asymmetric caps", A.PRICE, 2, 0.3, 0.1, 0.0, None),
    # 8. Smallest and a large shift time (base case S = 2 lies between)
    ("8a S = 1", A.PRICE, 1, 0.2, 0.2, 0.0, None),
    ("8b S = 12", A.PRICE, 12, 0.2, 0.2, 0.0, None),
    # 9. DR cost higher than any gain: a shift costs 2C = 100 EUR/MWh (up + down),
    #    the largest price difference is 95 - 34 = 61 EUR/MWh -> no shifting
    ("9 High DR cost", A.PRICE, 2, 0.2, 0.2, 50.0, 0.0),
]

edge_rows = []
for name, price, S, dr_inc, dr_red, C, expected in edge_cases:
    a = A.solve(price, D0, S, dr_inc, dr_red, C)
    b = B.solve(price, D0, S, dr_inc, dr_red, C, "both")

    # Direction of model A's shifts: x[h, hp] is recovered at h, reduced at hp
    x = a["x_down"]
    H, HP = np.meshgrid(np.arange(N_HOURS), np.arange(N_HOURS), indexing="ij")
    delay = (1 <= (H - HP) % N_HOURS) & ((H - HP) % N_HOURS <= S)   # recovered after reduced
    across = np.abs(H - HP) > S                                       # crosses midnight

    edge_rows.append({
        "Case": name, "S [h]": S, "DR_inc": dr_inc, "DR_red": dr_red, "C": C,
        "Saving A [EUR]": a["saving"], "Saving B [EUR]": b["saving"],
        "Difference [EUR]": a["saving"] - b["saving"],
        "Expected saving [EUR]": expected,
        "Advanced A [MWh]": x[~delay].sum(), "Delayed A [MWh]": x[delay].sum(),
        "Across midnight A [MWh]": x[across].sum(),
        "B demand not in A [MWh]": b_demand_in_a(price, D0, S, dr_inc, dr_red,
                                                 b["up"], b["down"]),
        # used for the direction checks below, not saved
        "_adv_in_day": x[~delay & ~across].sum(), "_del_in_day": x[delay & ~across].sum(),
    })

edge = pd.DataFrame(edge_rows).set_index("Case")
edge_table = edge.drop(columns=["_adv_in_day", "_del_in_day"]).round(2) + 0.0  # + 0.0 turns -0.00 into 0.00
edge_table["S [h]"] = edge["S [h]"]    # keep S as whole hours
print("\n=== Edge cases ===")
print(edge_table.to_string())
edge_table.to_csv("edge_case_results.csv")
print("Edge case results saved to edge_case_results.csv\n")


# Checks: print [OK] or [FAIL] for each expected result
def report(ok, text):
    print(f"[{'OK' if ok else 'FAIL'}] {text}")


report((edge["Difference [EUR]"].abs() < TOL).all(), "Same saving in model A and B in all edge cases")
report((edge["B demand not in A [MWh]"] < TOL).all(),
       "A can reproduce B's demand profile in all edge cases")

has_expected = edge["Expected saving [EUR]"].notna()
for name, row in edge[has_expected].iterrows():
    report(abs(row["Saving A [EUR]"] - row["Expected saving [EUR]"]) < TOL,
           f"{name}: saving = hand-calculated {row['Expected saving [EUR]']:.2f} EUR")

report(abs(edge.loc["4 Across midnight", "Across midnight A [MWh]"] - 0.2 * D0[0]) < TOL,
       f"4 Across midnight: {0.2 * D0[0]:.1f} MWh moved across midnight to hour 0")
report(edge.loc["5 Increasing price", "_del_in_day"] < TOL,
       "5 Increasing price: no load delayed within the day (only across midnight)")
report(edge.loc["6 Decreasing price", "_adv_in_day"] < TOL,
       "6 Decreasing price: no load advanced within the day (only across midnight)")
s1, s12 = edge.loc["8a S = 1", "Saving A [EUR]"], edge.loc["8b S = 12", "Saving A [EUR]"]
report(s1 <= ra["saving"] <= s12,
       f"8 Saving grows with S: {s1:.0f} (S = 1) <= {ra['saving']:.0f} (S = 2) <= {s12:.0f} (S = 12)")
report(edge.loc["9 High DR cost", "Advanced A [MWh]"] + edge.loc["9 High DR cost", "Delayed A [MWh]"] < TOL,
       "9 High DR cost: no load shifted")

# =============================================================================
# PART 3: RANDOM CASES
# =============================================================================
rng = np.random.default_rng(SEED)
rows = []

for case in range(N_CASES):
    price = rng.uniform(20, 120, N_HOURS)        # EUR/MWh
    demand = rng.uniform(30, 90, N_HOURS)        # MWh/h
    S = int(rng.choice(S_OPTIONS))
    dr_inc = float(rng.choice(CAP_OPTIONS))
    dr_red = float(rng.choice(CAP_OPTIONS))
    C = float(rng.choice(C_OPTIONS))

    ma, ta = timed_solve(A.build, price, demand, S, dr_inc, dr_red, C)
    mb, tb = timed_solve(B.build, price, demand, S, dr_inc, dr_red, C, "both")

    up_b = np.clip(mb.variables["y_up"].solution.values, 0, None)
    down_b = np.clip(mb.variables["y_down"].solution.values, 0, None)

    rows.append({
        "case": case, "S": S, "dr_inc": dr_inc, "dr_red": dr_red, "C": C,
        "saving_A": -ma.objective.value, "saving_B": -mb.objective.value,
        "B_not_in_A": b_feasible_in_a(price, demand, S, dr_inc, dr_red, up_b, down_b),
        "B_demand_not_in_A": b_demand_in_a(price, demand, S, dr_inc, dr_red, up_b, down_b),
        "vars_A": int(ma.nvars), "vars_B": int(mb.nvars),
        "cons_A": int(ma.ncons), "cons_B": int(mb.ncons),
        "time_A": ta, "time_B": tb,
    })

df = pd.DataFrame(rows)
df["diff"] = df["saving_A"] - df["saving_B"]
df["same"] = df["diff"].abs() < TOL
df["B_feasible_in_A"] = df["B_not_in_A"] < TOL
df["B_demand_in_A"] = df["B_demand_not_in_A"] < TOL

print(f"\n=== Random cases: {N_CASES} cases, {N_HOURS} hours ===")
print(f"Same saving in {df['same'].sum()} of {N_CASES} cases")
print(f"Largest difference: {df['diff'].abs().max():.2e} EUR")
print(f"B's exact up/down is also feasible in A in {df['B_feasible_in_A'].sum()} of {N_CASES} cases")
print(f"B's demand profile can be reproduced by A in {df['B_demand_in_A'].sum()} of {N_CASES} cases")

if not df["same"].all():
    print("\nCases where the savings differ:")
    print(df.loc[~df["same"], ["case", "S", "dr_inc", "dr_red", "C",
                               "saving_A", "saving_B", "diff"]].to_string(index=False))

print("\nB's solution feasible in A, by DR cost C:")
print(df.groupby("C")["B_feasible_in_A"].agg(["sum", "count"])
        .rename(columns={"sum": "feasible", "count": "cases"}).to_string())

print("\nModel size and solve time by shift time S (averages):")
summary = df.groupby("S").agg(
    cases=("case", "count"),
    vars_A=("vars_A", "mean"), vars_B=("vars_B", "mean"),
    cons_A=("cons_A", "mean"), cons_B=("cons_B", "mean"),
    time_A_ms=("time_A", lambda t: 1000 * t.mean()),
    time_B_ms=("time_B", lambda t: 1000 * t.mean()),
).round(1)
print(summary.to_string())

df.to_csv("comparison_A_B.csv", index=False)
print("\nFull results saved to comparison_A_B.csv")

# =============================================================================
# PLOTS
# =============================================================================
# Figure 1: saving A vs saving B (all points on the diagonal = identical)
fig, ax = plt.subplots(figsize=(8, 7.5))
ax.scatter(df["saving_A"], df["saving_B"], s=14, alpha=0.7,
           label=f"Random case (n = {N_CASES})")
lim = [min(0, df[["saving_A", "saving_B"]].min().min()),
       df[["saving_A", "saving_B"]].max().max() * 1.05]
ax.plot(lim, lim, color="grey", ls="--", lw=1, label="Equal saving (Model A = Model B)")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")                 # square, so the diagonal is at 45 degrees
ax.set_xlabel("Saving, Model A [EUR]")
ax.set_ylabel("Saving, Model B [EUR]")
ax.legend(loc="upper left", fontsize=18)
fig.tight_layout()
fig.savefig("comparison_parity.png", dpi=150)
print("Plot saved to comparison_parity.png")

# Figure 2: number of variables vs shift time
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.plot(summary.index, summary["vars_A"], marker="o", label="Model A")
ax.plot(summary.index, summary["vars_B"], marker="s", label="Model B")
ax.set_xticks(summary.index)           # a tick for every shift time
ax.set_xlabel("Shift time S [h]")
ax.set_ylabel(f"Number of variables ({N_HOURS} h)")
ax.set_ylim(bottom=0)                  # start at 0 so the sizes are compared fairly
ax.legend()
fig.tight_layout()
fig.savefig("comparison_size.png", dpi=150)
print("Plot saved to comparison_size.png")
