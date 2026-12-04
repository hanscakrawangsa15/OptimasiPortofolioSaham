"""Demo kendala opsional (bobot minimum, batas sektor, biaya transaksi) pada kasus tetap.

Setiap kendala dinyalakan sendiri-sendiri dan bersama-sama, dibandingkan dengan model dasar (tanpa kendala tambahan).
Parameter algoritma = parameter beku Fase 1, yang ditala TANPA kendala ini. Hasil ke hasil/csv/kendala_tambahan_*.csv;
tidak menimpa hasil Fase 1 dan Fase 2. Jalankan:  python3 src/kendala.py
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

if __package__ is None:
    for _p in (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))):
        if _p not in sys.path:
            sys.path.insert(0, _p)

import config
from algorithms.brute_force_k2 import brute_force_k2
from data import buat_problem, muat_jendela, muat_sektor
from evaluasi import metrik_uji, nilai_uji
from parameter import kw_terpilih
from penalaan import MODUL

ALGO = ("GA", "PSO", "SA", "DE")
SKENARIO = {
    "Dasar (tanpa kendala tambahan)": {},
    "Bobot minimum 5%": {"w_min": 0.05},
    "Batas sektor 40%": {"cap_sektor": 0.40},
    "Biaya beli 0,15% + jual 0,25%": {"biaya_beli": 0.0015, "biaya_jual": 0.0025},
    "Semua kendala sekaligus": {"w_min": 0.05, "cap_sektor": 0.40, "biaya_beli": 0.0015, "biaya_jual": 0.0025},
}
KONDISI = [(K, D) for K in (7, 10) for D in (5e6, 100e6)]
OUT = os.path.join(config.HASIL_DIR, "csv")


def _run(a):
    algo, nama, kw, K, D, seed = a
    w = muat_jendela("kasus_tetap")
    P = buat_problem(w, K, D=D, **kw)
    r = MODUL[algo].run(P, seed=seed, **kw_terpilih(algo))
    peta = muat_sektor()
    tick = P.tickers
    sek = {}
    for i in np.where(r.lots > 0)[0]:
        sek[peta[tick[i]]] = sek.get(peta[tick[i]], 0.0) + r.lots[i] * P.harga_lot[i] / P.D
    v = nilai_uji(P, r.lots, w["return_uji"])
    m = metrik_uji(v, P.D)
    pos = r.lots * P.harga_lot
    return dict(skenario=nama, algoritma=algo, K=K, D=D, seed=seed, R=r.R, sigma=r.sigma, layak=bool(r.feasible),
                jumlah_saham=int((r.lots > 0).sum()), bobot_terbesar=float(pos.max() / D) if pos.max() > 0 else 0.0,
                sektor_terbesar=max(sek.values()) if sek else 0.0, jumlah_sektor=len(sek),
                kas=float(1.0 - pos.sum() * (1 + P.biaya_beli) / D), biaya_beli_rp=float(pos.sum() * P.biaya_beli),
                return_uji=m["setara_tahun"], nilai_akhir=float(v[-1]), lots=";".join(map(str, r.lots)))


def k2(proses=None):
    """Optimum brute force K = 2 di bawah tiap kendala dan hasil metaheuristik (30 seed)."""
    baris = []
    for nama, kw in SKENARIO.items():
        P = buat_problem(muat_jendela("kasus_tetap"), 2, **kw)
        bf = brute_force_k2(P)["kas bebas"]
        hasil = {}
        for a in ALGO:
            Rs = [MODUL[a].run(P, seed=s, **kw_terpilih(a)).R for s in range(10)]
            hasil[a] = max(Rs)
        baris.append(dict(skenario=nama, R_optimum_brute_force=bf[0], portofolio=str(bf[1]),
                          **{f"R terbaik {a}": hasil[a] for a in ALGO}))
    return pd.DataFrame(baris)


def main(proses=None, seeds=range(10)):
    t0 = time.perf_counter()
    tugas = [(a, n, kw, K, D, s) for (K, D) in KONDISI for n, kw in SKENARIO.items() for a in ALGO for s in seeds]
    if proses and proses > 1:
        with ProcessPoolExecutor(max_workers=proses) as ex:
            hasil = list(ex.map(_run, tugas, chunksize=max(1, len(tugas) // (proses * 16))))
    else:
        hasil = [_run(t) for t in tugas]
    df = pd.DataFrame(hasil)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "kendala_tambahan_run.csv"), index=False)
    ring = df.groupby(["K", "D", "skenario", "algoritma"]).agg(
        jumlah_saham=("jumlah_saham", "median"), bobot_terbesar=("bobot_terbesar", "median"),
        sektor_terbesar=("sektor_terbesar", "median"), jumlah_sektor=("jumlah_sektor", "median"),
        R=("R", "median"), kas=("kas", "median"), return_uji=("return_uji", "median"), layak=("layak", "mean")).reset_index()
    ring.to_csv(os.path.join(OUT, "kendala_tambahan_ringkasan.csv"), index=False)
    k2(proses).to_csv(os.path.join(OUT, "kendala_tambahan_k2.csv"), index=False)
    print(f"{len(df)} run dalam {time.perf_counter() - t0:.1f} dtk")
    return df


if __name__ == "__main__":
    main(proses=os.cpu_count())
