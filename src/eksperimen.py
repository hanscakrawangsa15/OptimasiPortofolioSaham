"""Fase 2: GA, PSO, SA, DE, dan PSO-SA.

Eksperimen pada 30 masalah (6 data x 5 nilai K) x 30 seed.
Semua algoritma menggunakan anggaran evaluasi dan konfigurasi problem yang sama.

C7a aktif: anggaran modal memperhitungkan biaya beli dan estimasi biaya jual.
C7b nonaktif: tidak ada batas total biaya transaksi.

Keluaran:
- hasil/csv/fase2_hasil.csv
- hasil/csv/fase2_riwayat.csv

Jalankan: python3 src/eksperimen.py
"""
import os

# Batasi thread komputasi agar tidak membebani memori.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

if __package__ is None:
    for _p in (
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        os.path.dirname(os.path.abspath(__file__)),
    ):
        if _p not in sys.path:
            sys.path.insert(0, _p)

import config
from data import NAMA_DATA, buat_problem, muat_jendela
from evaluasi import komponen_akhir, metrik_uji, nilai_uji
from parameter import kw_terpilih
from penalaan import MODUL


# ============================================================
# KONFIGURASI EKSPERIMEN
# ============================================================

ALGORITMA = ("GA", "PSO", "SA", "DE", "PSO-SA")

BERKAS = os.path.join(
    config.HASIL_DIR, "csv", "fase2_hasil.csv"
)

BERKAS_RIWAYAT = os.path.join(
    config.HASIL_DIR, "csv", "fase2_riwayat.csv"
)

# Biaya transaksi
BIAYA_BELI = 0.001933
BIAYA_JUAL = 0.003933

# C7a aktif dan C7b nonaktif
KW_PROBLEM_FASE2 = {
    "biaya_beli": BIAYA_BELI,
    "biaya_jual": BIAYA_JUAL,
    "anggaran_biaya_jual": True,
    "batas_biaya": None,
}


# ============================================================
# DAFTAR MASALAH
# ============================================================

def daftar_masalah(data=NAMA_DATA, ks=config.K_LIST):
    """Membentuk kombinasi data dan nilai K."""
    return [(d, K) for d in data for K in ks]


@lru_cache(maxsize=None)
def _muat(data):
    """Memuat data window dan menyimpan hasilnya dalam cache."""
    return muat_jendela(data)


def _problem(data, K, kw_problem):
    """Membentuk problem dengan konfigurasi yang konsisten."""
    return buat_problem(
        _muat(data),
        K,
        mult=config.TUNING_MULT,
        **kw_problem
    )


# ============================================================
# SATU EKSPERIMEN
# ============================================================


def _satu_run(argumen):
    """
    Satu kali eksekusi algoritma menghasilkan:
    1. Ringkasan hasil optimasi dan evaluasi out-of-sample.
    2. Riwayat konvergensi dari eksekusi yang sama.
    """
    algoritma, data, K, seed, budget, kw, kw_problem = argumen

    w = _muat(data)
    P = _problem(data, K, kw_problem)

    # --------------------------------------------------------
    # Jalankan algoritma satu kali dan ambil riwayatnya
    # --------------------------------------------------------

    if algoritma == "PSO-SA":
        # PSO-SA menggunakan trace, bukan history.
        r = MODUL[algoritma].run(
            P,
            budget=budget,
            seed=seed,
            trace=True,
            **kw
        )

        trace = r.trace

        riwayat = [
            (
                algoritma,
                data,
                K,
                seed,
                int(n),
                float(v) if viol <= 1e-12 else np.nan,
            )
            for n, v, viol in zip(
                trace["n_eval"],
                trace["gbest_R"],
                trace["gbest_viol"],
            )
        ]

    else:
        # GA, PSO, SA, dan DE menggunakan history.
        r = MODUL[algoritma].run(
            P,
            budget=budget,
            seed=seed,
            **kw
        )

        riwayat = [
            (
                algoritma,
                data,
                K,
                seed,
                int(n),
                float(v),
            )
            for n, v in r.history
        ]

    # --------------------------------------------------------
    # Evaluasi out-of-sample
    # --------------------------------------------------------

    r_uji = w["return_uji"]

    nilai = nilai_uji(P, r.lots, r_uji)
    m = metrik_uji(nilai, P.D)

    saham_akhir, kas_akhir = komponen_akhir(
        P, r.lots, r_uji
    )

    pos = r.lots * P.harga_lot

    hasil = dict(
        algoritma=algoritma,
        data=data,
        K=K,
        seed=seed,

        # Konfigurasi problem
        sigma_max=P.sigma_max,
        biaya_beli=P.biaya_beli,
        biaya_jual=P.biaya_jual,
        C7a=bool(P.anggaran_biaya_jual),
        C7b=bool(P.batas_biaya is not None),

        # Hasil optimasi in-sample
        R=r.R,
        sigma=r.sigma,
        viol=r.viol,
        layak=bool(r.feasible),
        n_eval=r.n_eval,
        eval_terbaik=r.n_eval_best,
        detik=r.seconds,

        # Komposisi portofolio
        jumlah_saham=int((r.lots > 0).sum()),
        kas=float((P.D - pos.sum()) / P.D),
        g0=float(np.clip(r.x[-1], 0.0, 1.0)),
        lots=";".join(map(str, r.lots)),

        # Hasil evaluasi out-of-sample
        return_uji_total=m["total"],
        return_uji_tahunan=m["setara_tahun"],
        vol_uji=m["vol"],
        mdd_uji=m["mdd"],
        sharpe_uji=m["sharpe"],
        cvar95_uji=m["cvar95"],

        shrinkage=m["setara_tahun"] - r.R,
        nilai_akhir_uji=float(nilai[-1]),
        saham_akhir_uji=saham_akhir,
        kas_akhir_uji=kas_akhir,
        risiko_uji_memenuhi=bool(
            m["vol"] <= P.sigma_max
        ),
    )

    return hasil, riwayat

# ============================================================
# MENJALANKAN SELURUH EKSPERIMEN
# ============================================================


def jalankan(
    algoritma=ALGORITMA,
    masalah=None,
    seeds=config.SEEDS_FASE2,
    budget=config.BUDGET_EVAL,
    proses=None,
    kw=None,
    cetak=print,
    kw_problem=None,
    sertakan_riwayat=False,
):
    """
    Menjalankan kombinasi algoritma, masalah, dan seed.

    Jika sertakan_riwayat=True:
    mengembalikan (df_hasil, df_riwayat)
    dari eksekusi algoritma yang sama.
    """

    masalah = masalah or daftar_masalah()

    if kw is None:
        kw = {
            a: kw_terpilih(a)
            for a in algoritma
        }

    for a in algoritma:
        if kw.get(a) is None:
            raise ValueError(
                f"Parameter {a} belum tersedia. "
                "Periksa parameter beku terlebih dahulu."
            )

    kw_problem = dict(
        KW_PROBLEM_FASE2 if kw_problem is None
        else kw_problem
    )

    tugas = [
        (a, d, K, s, budget, kw[a], kw_problem)
        for (d, K) in masalah
        for a in algoritma
        for s in seeds
    ]

    t0 = time.perf_counter()

    if proses and proses > 1:
        with ProcessPoolExecutor(
            max_workers=proses
        ) as ex:
            hasil_run = list(
                ex.map(
                    _satu_run,
                    tugas,
                    chunksize=max(
                        1,
                        len(tugas) // (proses * 16)
                    ),
                )
            )
    else:
        hasil_run = [
            _satu_run(t)
            for t in tugas
        ]

    # Pisahkan hasil utama dan riwayat.
    hasil = [
        item[0]
        for item in hasil_run
    ]

    baris_riwayat = [
        baris
        for item in hasil_run
        for baris in item[1]
    ]

    df = pd.DataFrame(hasil)

    df_riwayat = pd.DataFrame(
        baris_riwayat,
        columns=[
            "algoritma",
            "data",
            "K",
            "seed",
            "n_eval",
            "R",
        ],
    )

    cetak(
        f"{len(hasil)} run selesai dalam "
        f"{time.perf_counter() - t0:.1f} detik."
    )

    if sertakan_riwayat:
        return df, df_riwayat

    return df

# ============================================================
# RIWAYAT KONVERGENSI
# ============================================================

def _run_riwayat(argumen):
    algoritma, data, K, seed, budget, kw, kw_problem = argumen

    P = _problem(data, K, kw_problem)

    if algoritma == "PSO-SA":
        # PSO-SA menggunakan trace, bukan history.
        r = MODUL[algoritma].run(
            P,
            budget=budget,
            seed=seed,
            trace=True,
            **kw
        )

        trace = r.trace

        # Hanya mencatat return ketika solusi sudah layak.
        return [
            (
                algoritma,
                data,
                K,
                seed,
                int(n),
                float(v) if viol <= 1e-12 else np.nan,
            )
            for n, v, viol in zip(
                trace["n_eval"],
                trace["gbest_R"],
                trace["gbest_viol"],
            )
        ]

    # Algoritma lain menggunakan history.
    r = MODUL[algoritma].run(
        P,
        budget=budget,
        seed=seed,
        **kw
    )

    return [
        (
            algoritma,
            data,
            K,
            seed,
            int(n),
            float(v),
        )
        for n, v in r.history
    ]


def jalankan_riwayat(
    algoritma=ALGORITMA,
    masalah=None,
    seeds=config.SEEDS_FASE2,
    budget=config.BUDGET_EVAL,
    proses=None,
    kw=None,
    kw_problem=None,
):
    """Menghasilkan data riwayat konvergensi seluruh algoritma."""

    masalah = masalah or daftar_masalah()

    if kw is None:
        kw = {
            a: kw_terpilih(a)
            for a in algoritma
        }

    for a in algoritma:
        if kw.get(a) is None:
            raise ValueError(
                f"Parameter {a} belum tersedia."
            )

    kw_problem = dict(
        KW_PROBLEM_FASE2 if kw_problem is None
        else kw_problem
    )

    tugas = [
        (a, d, K, s, budget, kw[a], kw_problem)
        for (d, K) in masalah
        for a in algoritma
        for s in seeds
    ]

    if proses and proses > 1:
        with ProcessPoolExecutor(
            max_workers=proses
        ) as ex:
            hasil = list(
                ex.map(
                    _run_riwayat,
                    tugas,
                    chunksize=max(
                        1,
                        len(tugas) // (proses * 16)
                    ),
                )
            )
    else:
        hasil = [
            _run_riwayat(t)
            for t in tugas
        ]

    baris = [
        item
        for riwayat in hasil
        for item in riwayat
    ]

    return pd.DataFrame(
        baris,
        columns=[
            "algoritma",
            "data",
            "K",
            "seed",
            "n_eval",
            "R",
        ],
    )


# ============================================================
# MAIN
# ============================================================


def main(proses=None):
    """
    Menjalankan eksperimen Fase 2 satu kali.
    Hasil utama dan riwayat konvergensi disimpan terpisah.
    """

    print("=" * 60)
    print("EKSPERIMEN FASE 2")
    print("=" * 60)

    kw = {
        a: kw_terpilih(a)
        for a in ALGORITMA
    }

    # Validasi parameter beku seluruh algoritma.
    for a in ALGORITMA:
        if not kw[a]:
            raise ValueError(
                f"Parameter beku {a} tidak ditemukan. "
                "Pastikan tuning sudah dilakukan."
            )

    print("\nAlgoritma:", ALGORITMA)
    print("Jumlah masalah:", len(daftar_masalah()))
    print("Jumlah seed:", len(config.SEEDS_FASE2))
    print("Budget per run:", config.BUDGET_EVAL)
    print("Parameter algoritma:", kw)

    print("\nKonfigurasi biaya:")
    print("Biaya beli:", BIAYA_BELI)
    print("Biaya jual:", BIAYA_JUAL)
    print(
        "C7a aktif:",
        KW_PROBLEM_FASE2["anggaran_biaya_jual"]
    )
    print(
        "C7b aktif:",
        KW_PROBLEM_FASE2["batas_biaya"] is not None
    )

    # --------------------------------------------------------
    # Jalankan optimasi satu kali untuk menghasilkan dua output
    # --------------------------------------------------------

    print("\nMemulai eksperimen dan pencatatan riwayat...")

    df, df_riwayat = jalankan(
        proses=proses,
        kw=kw,
        kw_problem=KW_PROBLEM_FASE2,
        sertakan_riwayat=True,
    )

    # --------------------------------------------------------
    # Simpan hasil utama
    # --------------------------------------------------------

    os.makedirs(
        os.path.dirname(BERKAS),
        exist_ok=True
    )

    df.to_csv(
        BERKAS,
        index=False
    )

    print("\nHasil eksperimen tersimpan:")
    print(BERKAS)
    print("Ukuran:", df.shape)

    # --------------------------------------------------------
    # Simpan riwayat konvergensi
    # --------------------------------------------------------

    df_riwayat.to_csv(
        BERKAS_RIWAYAT,
        index=False
    )

    print("\nRiwayat konvergensi tersimpan:")
    print(BERKAS_RIWAYAT)
    print("Ukuran:", df_riwayat.shape)

    print("\nEksperimen Fase 2 selesai.")

    return df, df_riwayat

if __name__ == "__main__":
    main(proses=2)
