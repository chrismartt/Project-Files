SDOF Internship Computational Package

Contents:
- sdof_internship_analysis.py: reproducible Python implementation
- figures/: seven generated figures (300 dpi)
- convergence_results.csv: Euler/RK4 convergence table
- damping_results.csv: damping-ratio sweep
- selected_period_results.csv: selected natural-period results
- natural_period_sweep.csv: dense natural-period sweep
- Numerical_results_tables.xlsx: consolidated numerical tables

Requirements:
    pip install numpy scipy matplotlib pandas openpyxl

Run:
    python sdof_internship_analysis.py

Model:
    u'' + 2*zeta*wn*u' + wn^2*u = -A*sin(Omega_g*t)*exp(-alpha*t)

Parameters:
    A=3.0 m/s^2, Tg=0.5 s, alpha=0.25 1/s
    baseline Tn=1.0 s, zeta=0.05, duration=20 s

The reference solution uses SciPy solve_ivp with DOP853, rtol=atol=1e-13.
