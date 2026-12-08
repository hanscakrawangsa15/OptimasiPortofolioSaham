"""Hybrid Particle Swarm Optimization + Simulated Annealing.

Uses the existing 2N+1 chromosome, decoder, Deb feasibility rules, and a
single shared Evaluator so PSO and SA consume the same evaluation budget.
"""

import time

import numpy as np

import config
from decoder import init_population
from fitness import Evaluator, deb_lebih_baik, deb_urut
from parameter import kw_terpilih
from algorithms.sa import (
    generate_neighbor,
    accept_neighbor,
    calibrate_temperature,
)


PSOSA_AWAL = {
    "n": 40,
    "w": 0.7,
    "c1": 1.5,
    "c2": 1.5,
    "v_maks": 0.2,
    "n_seed": None,

    # Parameter hybrid PSO-SA
    "sa_interval": 5,
    "sa_top": 2,
    "sa_budget_per_particle": 100,

    # Parameter SA
    "T_end_ratio": 0.001,
    "p_swap": 0.35,
    "p_cash": 0.20,
    "sigma_mut": 0.10,
    "calibration_samples": 30,
    "target_acceptance": 0.80,
}

# Parameter hasil tuning dapat dimuat melalui file parameter beku.
PSOSA_TERPILIH = kw_terpilih("PSO-SA")


def _refine_with_sa(
    x0,
    R0,
    sigma0,
    viol0,
    P,
    ev,
    rng,
    prm,
    max_evals,
):
    """Memperbaiki satu partikel PSO menggunakan Simulated Annealing."""

    if ev.n_eval >= ev.budget or max_evals <= 0:
        return (
            x0.copy(),
            float(R0),
            float(sigma0),
            float(viol0),
        )

    x = x0.copy()

    R_cur = float(R0)
    sigma_cur = float(sigma0)
    viol_cur = float(viol0)

    T_R = max(abs(R_cur) * 0.05, 1e-4)
    T_v = max(P.sigma_max * 0.05, 1e-5)

    start_eval = ev.n_eval

    local_limit = min(
        ev.budget,
        start_eval + int(max_evals),
    )

    n_cal = min(
        int(prm["calibration_samples"]),
        max(0, local_limit - ev.n_eval - 1),
    )

    # Kalibrasi temperatur awal SA.
    T0 = calibrate_temperature(
        x,
        R_cur,
        viol_cur,
        P,
        ev,
        rng,
        n_samples=n_cal,
        target_acceptance=prm["target_acceptance"],
        p_swap=prm["p_swap"],
        p_cash=prm["p_cash"],
        sigma_mut=prm["sigma_mut"],
        T_R=T_R,
        T_v=T_v,
    )

    T0 = max(float(T0), 1e-12)

    remaining = local_limit - ev.n_eval

    if remaining <= 0:
        return x, R_cur, sigma_cur, viol_cur

    T_end = T0 * prm["T_end_ratio"]

    alpha = (T_end / T0) ** (1.0 / remaining)

    T = T0

    # Proses pencarian lokal SA.
    while ev.n_eval < local_limit:

        y = generate_neighbor(
            x,
            P,
            rng,
            p_swap=prm["p_swap"],
            p_cash=prm["p_cash"],
            sigma_mut=prm["sigma_mut"],
        )

        R_new, sigma_new, v_new = ev.evaluate(y)

        R_new = float(R_new[0])
        sigma_new = float(sigma_new[0])
        v_new = float(v_new[0])

        # Keputusan penerimaan berdasarkan Deb dan Metropolis.
        if accept_neighbor(
            R_new,
            v_new,
            R_cur,
            viol_cur,
            T_R * T,
            T_v * T,
            rng,
        ):
            x = y

            R_cur = R_new
            sigma_cur = sigma_new
            viol_cur = v_new

        # Cooling schedule geometrik.
        T = max(T_end, T * alpha)

    return x, R_cur, sigma_cur, viol_cur


def run(
    P,
    budget=config.BUDGET_EVAL,
    seed=0,
    trace=False,
    **kw,
):
    """Menjalankan satu eksperimen hybrid PSO-SA."""

    prm = {
        **PSOSA_AWAL,
        **PSOSA_TERPILIH,
        **kw,
    }

    # Validasi parameter.
    if budget < 1:
        raise ValueError("budget must be positive")

    if prm["n"] < 1:
        raise ValueError("n must be positive")

    if not 0 < prm["T_end_ratio"] < 1:
        raise ValueError("T_end_ratio must be between 0 and 1")

    if prm["sa_interval"] < 1:
        raise ValueError("sa_interval must be positive")

    if prm["sa_top"] < 1:
        raise ValueError("sa_top must be positive")

    if prm["sa_budget_per_particle"] < 1:
        raise ValueError(
            "sa_budget_per_particle must be positive"
        )

    if prm["p_swap"] < 0 or prm["p_cash"] < 0:
        raise ValueError("SA probabilities must be nonnegative")

    if prm["p_swap"] + prm["p_cash"] > 1:
        raise ValueError(
            "p_swap + p_cash must not exceed 1"
        )

    if not 0 < prm["target_acceptance"] < 1:
        raise ValueError(
            "target_acceptance must be between 0 and 1"
        )

    rng = np.random.default_rng(seed)

    # Satu evaluator digunakan bersama oleh PSO dan SA.
    ev = Evaluator(P, budget)

    t0 = time.perf_counter()

    n = int(prm["n"])
    d = P.n_genes
    vm = float(prm["v_maks"])

    # Inisialisasi populasi.
    n_seed = (
        config.n_semai(n)
        if prm["n_seed"] is None
        else prm["n_seed"]
    )

    x = init_population(
        P,
        rng,
        n,
        n_seed=n_seed,
    )

    vel = rng.uniform(
        -vm,
        vm,
        (n, d),
    )

    # Evaluasi populasi awal.
    initial_count = min(n, budget)

    R0, s0, v0 = ev.evaluate(
        x[:initial_count]
    )

    x = x[:initial_count].copy()
    vel = vel[:initial_count].copy()

    R = R0.copy()
    sigma = s0.copy()
    viol = v0.copy()

    # Personal best masing-masing partikel.
    pb_x = x.copy()
    pb_R = R.copy()
    pb_s = sigma.copy()
    pb_v = viol.copy()

    # Global best berdasarkan aturan Deb.
    g = int(
        deb_urut(pb_R, pb_v)[0]
    )

    # Penyimpanan trace.
    trace_rows = []

    sa_calls = 0
    iteration = 0

    def record(iteration):
        if not trace:
            return

        best_idx = int(
            deb_urut(pb_R, pb_v)[0]
        )

        trace_rows.append({
            "iteration": iteration,
            "n_eval": ev.n_eval,
            "gbest_R": float(pb_R[best_idx]),
            "gbest_sigma": float(pb_s[best_idx]),
            "gbest_viol": float(pb_v[best_idx]),
            "sa_calls": sa_calls,
        })

    record(iteration)

    # =====================================================
    # MAIN LOOP PSO-SA
    # =====================================================

    while ev.n_eval < budget:

        iteration += 1

        # -------------------------------------------------
        # 1. UPDATE PARTICLE SWARM OPTIMIZATION
        # -------------------------------------------------

        r1 = rng.random((len(x), d))
        r2 = rng.random((len(x), d))

        vel = (
            prm["w"] * vel
            + prm["c1"] * r1 * (pb_x - x)
            + prm["c2"] * r2 * (pb_x[g] - x)
        )

        # Batas kecepatan.
        vel = np.clip(
            vel,
            -vm,
            vm,
        )

        # Update posisi.
        x_new = x + vel

        # Posisi dijepit pada [0, 1].
        outside = (
            (x_new < 0.0)
            | (x_new > 1.0)
        )

        x_new = np.clip(
            x_new,
            0.0,
            1.0,
        )

        # Kecepatan dinolkan jika menabrak batas.
        vel = np.where(
            outside,
            0.0,
            vel,
        )

        # Evaluasi sesuai sisa anggaran.
        count = min(
            len(x_new),
            budget - ev.n_eval,
        )

        x[:count] = x_new[:count]

        R_new, s_new, v_new = ev.evaluate(
            x[:count]
        )

        R[:count] = R_new
        sigma[:count] = s_new
        viol[:count] = v_new

        # -------------------------------------------------
        # 2. UPDATE PERSONAL BEST
        # -------------------------------------------------

        improved = deb_lebih_baik(
            R[:count],
            viol[:count],
            pb_R[:count],
            pb_v[:count],
        )

        pb_x[:count][improved] = x[:count][improved]

        pb_R[:count][improved] = R[:count][improved]

        pb_s[:count][improved] = sigma[:count][improved]

        pb_v[:count][improved] = viol[:count][improved]

        # Update global best.
        g = int(
            deb_urut(pb_R, pb_v)[0]
        )

        if ev.n_eval >= budget:
            record(iteration)
            break

        # -------------------------------------------------
        # 3. SIMULATED ANNEALING REFINEMENT
        # -------------------------------------------------

        if iteration % int(prm["sa_interval"]) == 0:

            # Memilih beberapa partikel terbaik.
            order = deb_urut(
                pb_R,
                pb_v,
            )

            selected = order[
                :min(
                    int(prm["sa_top"]),
                    len(order),
                )
            ]

            for idx in selected:

                if ev.n_eval >= budget:
                    break

                # Memperbaiki partikel menggunakan SA.
                (
                    local_x,
                    local_R,
                    local_s,
                    local_v,
                ) = _refine_with_sa(
                    pb_x[idx],
                    pb_R[idx],
                    pb_s[idx],
                    pb_v[idx],
                    P,
                    ev,
                    rng,
                    prm,
                    prm["sa_budget_per_particle"],
                )

                sa_calls += 1

                # Solusi SA menggantikan pbest jika lebih baik
                # berdasarkan aturan Deb.
                better = deb_lebih_baik(
                    np.array([local_R]),
                    np.array([local_v]),
                    np.array([pb_R[idx]]),
                    np.array([pb_v[idx]]),
                )[0]

                if better:
                    x[idx] = local_x

                    pb_x[idx] = local_x

                    pb_R[idx] = local_R
                    pb_s[idx] = local_s
                    pb_v[idx] = local_v

                # Perbarui global best.
                g = int(
                    deb_urut(pb_R, pb_v)[0]
                )

        record(iteration)

        # Berhenti jika evaluasi swarm terakhir hanya sebagian.
        if count < len(x):
            break

    # =====================================================
    # FINAL RESULT
    # =====================================================

    result = ev.hasil(
        seed,
        time.perf_counter() - t0,
    )

    if trace:
        result.trace = {
            "iteration": np.array([
                r["iteration"]
                for r in trace_rows
            ]),
            "n_eval": np.array([
                r["n_eval"]
                for r in trace_rows
            ]),
            "gbest_R": np.array([
                r["gbest_R"]
                for r in trace_rows
            ]),
            "gbest_sigma": np.array([
                r["gbest_sigma"]
                for r in trace_rows
            ]),
            "gbest_viol": np.array([
                r["gbest_viol"]
                for r in trace_rows
            ]),
            "sa_calls": np.array([
                r["sa_calls"]
                for r in trace_rows
            ]),
        }

    return result