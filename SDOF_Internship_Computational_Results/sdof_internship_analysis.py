"""
Reproducible SDOF seismic-response investigation.
Methods: Explicit Euler, classical RK4, and DOP853 reference.
Run from the folder containing this file:
    python sdof_internship_analysis.py

Outputs are written to SDOF_Internship_Computational_Results/.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path

OUT = Path("SDOF_Internship_Computational_Results")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

A, TG, ALPHA = 3.0, 0.5, 0.25
OMEGA_G = 2*np.pi/TG
T_END = 20.0
T_N_BASE, ZETA_BASE = 1.0, 0.05

def ground_accel(t):
    return A*np.sin(OMEGA_G*t)*np.exp(-ALPHA*t)

def rhs(t, x, Tn, zeta, forcing=True):
    wn = 2*np.pi/Tn
    ag = ground_accel(t) if forcing else 0.0
    return np.array([x[1], -2*zeta*wn*x[1]-wn**2*x[0]-ag])

def euler_solver(Tn, zeta, h, duration=T_END, forcing=True, initial=(0.,0.)):
    n = round(duration/h)
    t = np.linspace(0, duration, n+1)
    x = np.zeros((n+1, 2)); x[0] = initial
    for i in range(n):
        x[i+1] = x[i] + h*rhs(t[i], x[i], Tn, zeta, forcing)
    return t, x

def rk4_solver(Tn, zeta, h, duration=T_END, forcing=True, initial=(0.,0.)):
    n = round(duration/h)
    t = np.linspace(0, duration, n+1)
    x = np.zeros((n+1, 2)); x[0] = initial
    for i in range(n):
        ti, xi = t[i], x[i]
        k1 = rhs(ti, xi, Tn, zeta, forcing)
        k2 = rhs(ti+h/2, xi+h*k1/2, Tn, zeta, forcing)
        k3 = rhs(ti+h/2, xi+h*k2/2, Tn, zeta, forcing)
        k4 = rhs(ti+h, xi+h*k3, Tn, zeta, forcing)
        x[i+1] = xi + h*(k1+2*k2+2*k3+k4)/6
    return t, x

def reference(Tn, zeta, times, forcing=True, initial=(0.,0.)):
    sol = solve_ivp(
        lambda t, x: rhs(t, x, Tn, zeta, forcing),
        (times[0], times[-1]), initial, method="DOP853",
        t_eval=times, rtol=1e-13, atol=1e-13
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T

def analytical_free(t, u0=0.05, v0=0., Tn=1., zeta=.05):
    wn = 2*np.pi/Tn
    wd = wn*np.sqrt(1-zeta**2)
    return np.exp(-zeta*wn*t)*(
        u0*np.cos(wd*t)+(v0+zeta*wn*u0)/wd*np.sin(wd*t)
    )

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG/name, dpi=300, bbox_inches="tight")
    plt.close()

def main():
    # Figure 4.1: analytical free-vibration verification
    h = 0.01
    tf = np.arange(0, 5+h/2, h)
    exact = analytical_free(tf)
    te, xe = euler_solver(1., .05, h, 5., False, (.05, 0.))
    tk, xk = rk4_solver(1., .05, h, 5., False, (.05, 0.))
    err_e = np.max(np.abs(xe[:,0]-exact))
    err_k = np.max(np.abs(xk[:,0]-exact))
    print(f"Free-vibration errors: Euler={err_e:.6e} m; RK4={err_k:.6e} m")
    plt.figure(figsize=(9,5))
    plt.plot(tf, exact, label="Analytical", linewidth=2)
    plt.plot(te, xe[:,0], "--", label="Explicit Euler")
    plt.plot(tk, xk[:,0], ":", label="RK4", linewidth=2)
    plt.xlabel("Time (s)"); plt.ylabel("Relative displacement (m)")
    plt.title("Analytical and numerical free-vibration responses")
    plt.grid(True, alpha=.3); plt.legend()
    savefig("Figure_4_1_Free_vibration_verification.png")

    # Convergence table and common-grid reference solutions
    rows, stored = [], {}
    for h in [.02, .01, .005, .0025]:
        times = np.linspace(0, T_END, round(T_END/h)+1)
        ref = reference(1., .05, times)
        te, xe = euler_solver(1., .05, h)
        tk, xk = rk4_solver(1., .05, h)
        rows.append([h, len(times)-1, np.max(np.abs(xe[:,0])),
                     np.max(np.abs(xe[:,0]-ref[:,0])),
                     np.max(np.abs(xk[:,0])),
                     np.max(np.abs(xk[:,0]-ref[:,0]))])
        stored[h] = (times, ref, te, xe, tk, xk)
    conv = pd.DataFrame(rows, columns=[
        "h_s", "steps", "Euler_umax_m", "Euler_error_m",
        "RK4_umax_m", "RK4_error_m"])
    conv.to_csv(OUT/"convergence_results.csv", index=False)
    print("\nConvergence results:\n", conv.to_string(index=False))

    # Figure 4.2: error against time step
    plt.figure(figsize=(8,5))
    plt.loglog(conv.h_s, conv.Euler_error_m, "s--", label="Euler")
    plt.loglog(conv.h_s, conv.RK4_error_m, "o-", label="RK4")
    plt.xlabel("Time step, h (s)")
    plt.ylabel("Maximum absolute displacement error (m)")
    plt.title("Numerical convergence against DOP853 reference")
    plt.grid(True, which="both", alpha=.3); plt.legend()
    savefig("Figure_4_2_Convergence.png")

    # Figure 4.3: method comparison at h=0.01 s
    times, ref, te, xe, tk, xk = stored[.01]
    plt.figure(figsize=(9,5))
    plt.plot(times, ref[:,0], label="DOP853 reference", linewidth=2)
    plt.plot(te, xe[:,0], "--", label="Explicit Euler")
    plt.plot(tk, xk[:,0], ":", label="RK4", linewidth=2)
    plt.xlim(0, 5)
    plt.xlabel("Time (s)"); plt.ylabel("Relative displacement (m)")
    plt.title("Seismic displacement response: Euler and RK4 (h = 0.01 s)")
    plt.grid(True, alpha=.3); plt.legend()
    savefig("Figure_4_3_Euler_RK4_comparison.png")

    # Figure 4.4: synthetic ground acceleration
    tg = np.linspace(0, T_END, 4001)
    plt.figure(figsize=(9,5))
    plt.plot(tg, ground_accel(tg))
    plt.xlabel("Time (s)"); plt.ylabel("Ground acceleration (m/s²)")
    plt.title("Synthetic decaying-sinusoid ground acceleration")
    plt.grid(True, alpha=.3)
    savefig("Figure_4_4_Ground_acceleration.png")

    # Figure 4.5: baseline response
    times = np.linspace(0, T_END, 20001)
    base = reference(1., .05, times)
    imax = np.argmax(np.abs(base[:,0]))
    print(f"\nBaseline peak |u|={abs(base[imax,0]):.9f} m at t={times[imax]:.4f} s")
    plt.figure(figsize=(9,5))
    plt.plot(times, base[:,0])
    plt.xlabel("Time (s)"); plt.ylabel("Relative displacement (m)")
    plt.title("Baseline SDOF seismic response (Tn = 1.0 s, damping = 5%)")
    plt.grid(True, alpha=.3)
    savefig("Figure_4_5_Baseline_response.png")

    # Figure 4.6: damping sweep
    damp_rows = []
    plt.figure(figsize=(9,5))
    for z in [.02, .05, .10]:
        x = reference(1., z, times)
        damp_rows.append([z, np.max(np.abs(x[:,0]))])
        plt.plot(times, x[:,0], label=f"Damping ratio = {z:.0%}")
    plt.xlabel("Time (s)"); plt.ylabel("Relative displacement (m)")
    plt.title("Effect of damping ratio on seismic displacement response")
    plt.grid(True, alpha=.3); plt.legend()
    savefig("Figure_4_6_Damping_effect.png")
    damp = pd.DataFrame(damp_rows, columns=["damping_ratio", "max_abs_displacement_m"])
    damp.to_csv(OUT/"damping_results.csv", index=False)
    print("\nDamping results:\n", damp.to_string(index=False))

    # Figure 4.7: natural-period sweep and selected-period table
    periods = np.linspace(.2, 2.5, 231)
    sweep = []
    sweep_times = np.linspace(0, T_END, 4001)
    for Tn in periods:
        x = reference(Tn, .05, sweep_times)
        sweep.append([Tn, np.max(np.abs(x[:,0]))])
    sdf = pd.DataFrame(sweep, columns=["natural_period_s", "max_abs_displacement_m"])
    sdf.to_csv(OUT/"natural_period_sweep.csv", index=False)
    imax = sdf.max_abs_displacement_m.idxmax()
    print("\nMaximum in natural-period sweep:\n", sdf.loc[imax].to_dict())
    plt.figure(figsize=(9,5))
    plt.plot(sdf.natural_period_s, sdf.max_abs_displacement_m)
    plt.axvline(.5, linestyle="--", label="Excitation period = 0.5 s")
    plt.xlabel("Structural natural period, Tn (s)")
    plt.ylabel("Maximum absolute relative displacement (m)")
    plt.title("Maximum displacement versus structural natural period")
    plt.grid(True, alpha=.3); plt.legend()
    savefig("Figure_4_7_Natural_period_effect.png")

    selected = []
    for Tn in [.5, 1., 1.5, 2.]:
        x = reference(Tn, .05, times)
        selected.append([Tn, np.max(np.abs(x[:,0]))])
    pd.DataFrame(selected, columns=["natural_period_s", "max_abs_displacement_m"]).to_csv(
        OUT/"selected_period_results.csv", index=False)

    with pd.ExcelWriter(OUT/"Numerical_results_tables.xlsx") as writer:
        conv.to_excel(writer, sheet_name="Convergence", index=False)
        damp.to_excel(writer, sheet_name="Damping", index=False)
        pd.DataFrame(selected, columns=["natural_period_s","max_abs_displacement_m"]).to_excel(
            writer, sheet_name="Selected periods", index=False)
        sdf.to_excel(writer, sheet_name="Period sweep", index=False)

if __name__ == "__main__":
    main()
