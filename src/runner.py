"""Menjalankan beberapa seed, meringkas, dan membandingkan dua kelompok run."""
import numpy as np
from scipy.stats import mannwhitneyu

from algorithms import ga, gats, pso, pso_sa, sa, de, devns
from fitness import deb_better
from parameter import BERKAS_GATS, kw_terpilih
from pathlib import Path

BERKAS_DEVNS = str(Path(BERKAS_GATS).with_name("devns_parameter_beku.json"))

def _ga(P, seed, trace, kw):
    return ga.run(P, seed=seed, trace=trace, **kw)


def _pso(P, seed, trace, kw):
    return pso.run(P, seed=seed, trace=trace, **kw)


def _sa(P, seed, trace, kw):
    return sa.run(P, seed=seed, trace=trace, **kw)


def _de(P, seed, trace, kw):
    return de.run(P, seed=seed, trace=trace, **kw)


_JALAN = {"GA": _ga, "PSO": _pso, "SA": _sa, "DE": _de}

# Setiap algoritma punya dua varian: parameter awal (PDF) dan parameter terpilih (beku dari Fase 1).
# Nama tanpa akhiran ("GA", "SA", "DE") = parameter awal, sama seperti "PSO awal".
METODE = {
    "GA": lambda P, seed, trace: _ga(P, seed, trace, {}),
    "GA awal": lambda P, seed, trace: _ga(P, seed, trace, {}),
    "GA terpilih": lambda P, seed, trace: _ga(P, seed, trace, kw_terpilih("GA")),
    "PSO awal": lambda P, seed, trace: _pso(P, seed, trace, pso.PSO_AWAL),
    "PSO terpilih": lambda P, seed, trace: _pso(P, seed, trace, kw_terpilih("PSO") or pso.PSO_TERPILIH),
    "SA": lambda P, seed, trace: _sa(P, seed, trace, {}),
    "SA awal": lambda P, seed, trace: _sa(P, seed, trace, {}),
    "SA terpilih": lambda P, seed, trace: _sa(P, seed, trace, kw_terpilih("SA")),
    "DE": lambda P, seed, trace: _de(P, seed, trace, {}),
    "DE awal": lambda P, seed, trace: _de(P, seed, trace, {}),
    "DE terpilih": lambda P, seed, trace: _de(P, seed, trace, kw_terpilih("DE")),
    # pso_sa.run menimpa parameter awal dengan parameter beku, jadi varian awal harus mengirimnya eksplisit
    "PSO-SA": lambda P, seed, trace: pso_sa.run(P, seed=seed, trace=trace, **pso_sa.PSOSA_AWAL),
    "PSO-SA awal": lambda P, seed, trace: pso_sa.run(P, seed=seed, trace=trace, **pso_sa.PSOSA_AWAL),
    "PSO-SA terpilih": lambda P, seed, trace: pso_sa.run(P, seed=seed, trace=trace, **pso_sa.PSOSA_TERPILIH),
    "DEVNS": lambda P, seed, trace: devns.run(P, seed=seed, trace=trace),
    "DEVNS awal": lambda P, seed, trace: devns.run(P, seed=seed, trace=trace),
    "DEVNS terpilih": lambda P, seed, trace: devns.run(P, seed=seed, trace=trace, **kw_terpilih("DEVNS", BERKAS_DEVNS)),
    "GATS": lambda P, seed, trace: gats.run(P, seed=seed, trace=trace),
    "GATS awal": lambda P, seed, trace: gats.run(P, seed=seed, trace=trace),
    "GATS terpilih": lambda P, seed, trace: gats.run(P, seed=seed, trace=trace, **kw_terpilih("GATS", BERKAS_GATS)),
}


def nama_metode(algoritma, terpilih):
    """Nama kunci METODE untuk algoritma dasar (GA/PSO/SA/DE) dan varian parameternya."""
    if terpilih:
        return f"{algoritma} terpilih"
    return "PSO awal" if algoritma == "PSO" else algoritma


# Profil risiko investor -> pengali batas risiko (sigma_max = pengali x volatilitas portofolio 1/N)
PROFIL_RISIKO = {"Konservatif": 1.5, "Moderat": 2.0, "Agresif": 2.5}


def jalankan(metode, P, seeds, trace=False):
    if metode not in METODE:
        raise ValueError(f"metode tidak dikenal: {metode}")
    return [METODE[metode](P, int(s), trace) for s in seeds]


def terbaik(runs):
    """Run terbaik menurut aturan Deb."""
    b = runs[0]
    for r in runs[1:]:
        if deb_better((r.R, r.viol), (b.R, b.viol)):
            b = r
    return b


def ringkas(runs, R_ref=None, tol=1e-9):
    """Statistik R antar seed. sukses = pangsa run layak yang mencapai R_ref."""
    layak = np.array([r.feasible for r in runs])
    R = np.array([r.R for r in runs])
    Rl = R[layak] if layak.any() else np.array([np.nan])
    sukses = float(np.mean(layak & (R >= R_ref - tol))) if R_ref is not None else np.nan
    return dict(median=float(np.median(Rl)), std=float(np.std(Rl)), minimum=float(Rl.min()), maks=float(Rl.max()),
                layak=float(layak.mean()), sukses=sukses, detik=float(np.mean([r.seconds for r in runs])),
                eval_terbaik=float(np.median([r.n_eval_best for r in runs])))


def bandingkan(a, b, alpha=0.05):
    """Uji Mann-Whitney dua sisi atas R (run tak layak dihitung terburuk)."""
    Ra = [r.R if r.feasible else -1.0 for r in a]
    Rb = [r.R if r.feasible else -1.0 for r in b]
    if np.ptp(np.concatenate([Ra, Rb])) == 0:
        return dict(p=1.0, lebih_baik="tidak berbeda nyata")
    p = float(mannwhitneyu(Ra, Rb, alternative="two-sided")[1])
    if p >= alpha:
        return dict(p=p, lebih_baik="tidak berbeda nyata")
    return dict(p=p, lebih_baik="A" if np.median(Ra) > np.median(Rb) else "B")


def konvergensi(runs, fraksi=(0.9, 0.99)):
    """Kurva konvergensi antar seed (median dan kuartil R terbaik yang layak) dan titik capai.

    capai_X = evaluasi pertama saat median mencapai R_awal + X (R_akhir - R_awal), dengan R_awal = nilai median
    pertama yang terdefinisi (minimal separuh run sudah layak). layak_pertama = evaluasi saat titik itu muncul.
    """
    x = np.array([h[0] for h in runs[0].history])
    Y = np.array([[h[1] for h in r.history] for r in runs], float)
    ada = (~np.isnan(Y)).mean(axis=0) >= 0.5
    med, q1, q3 = (np.where(ada, np.nanpercentile(np.where(np.isnan(Y), np.nan, Y), q, axis=0), np.nan)
                   if ada.any() else np.full(len(x), np.nan) for q in (50, 25, 75))
    hasil = dict(evaluasi=x, median=med, q1=q1, q3=q3)
    if not ada.any():
        return {**hasil, "R_awal": np.nan, "R_akhir": np.nan, "layak_pertama": np.nan,
                "capai_90": np.nan, "capai_99": np.nan}
    i0 = int(np.argmax(ada))
    R0, R1 = float(med[i0]), float(med[-1])
    hasil.update(R_awal=R0, R_akhir=R1, layak_pertama=int(x[i0]))
    for f in fraksi:
        ambang = R0 + f * (R1 - R0)
        idx = np.where(ada & (med >= ambang - 1e-12))[0]
        hasil[f"capai_{int(round(f * 100))}"] = int(x[idx[0]])
    return hasil
