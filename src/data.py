"""Pemuatan jendela data (data/windows/*.npz) dan pembentukan Problem."""
import os

import numpy as np

import config
from problem import Problem

NAMA_DATA = ["kasus_tetap"] + [f"jendela_{i}" for i in range(1, config.N_JENDELA + 1)]


def muat_jendela(nama):
    """Baca data/windows/<nama>.npz: statistik latih, harga beli, sigma_max, dan data uji."""
    z = np.load(os.path.join(config.DATA_DIR, "windows", f"{nama}.npz"), allow_pickle=False)
    return dict(
        tickers=[str(t) for t in z["tickers"]],
        tanggal_latih_awal=str(z["tanggal_latih_awal"]), tanggal_latih_akhir=str(z["tanggal_latih_akhir"]),
        tanggal_uji_awal=str(z["tanggal_uji_awal"]), tanggal_uji_akhir=str(z["tanggal_uji_akhir"]),
        mu=z["mu"], cov=z["cov"], harga_beli=z["harga_beli"],
        return_uji=z["return_uji"], tanggal_uji=[str(t) for t in z["tanggal_uji"]],   # hanya evaluasi; TIDAK masuk Problem
        vol_benchmark=float(z["vol_benchmark"]),
        sigma_max={float(m): float(v) for m, v in zip(z["sigma_mult"], z["sigma_max"])})


def muat_sektor(path=None):
    """Peta {ticker tanpa .JK: sektor} dari data/sektor.csv (sektor Yahoo Finance)."""
    path = path or os.path.join(config.DATA_DIR, config.SEKTOR_CSV)
    d = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for baris in f:
            t, s = baris.rstrip("\n").split(",")[:2]
            d[t.replace(".JK", "")] = s
    return d


def buat_problem(w, K, D=config.D_UTAMA, mult=1.5, label="", w_min=None, cap_sektor=None, biaya_beli=None,
                 biaya_jual=None, anggaran_biaya_jual=None, batas_biaya=None):
    """Bentuk Problem. Kendala opsional (w_min, cap_sektor, biaya) bawaannya mati (nilai di config)."""
    w_min = config.W_MIN if w_min is None else w_min
    cap_sektor = config.CAP_SEKTOR if cap_sektor is None else cap_sektor
    biaya_beli = config.BIAYA_BELI if biaya_beli is None else biaya_beli
    biaya_jual = config.BIAYA_JUAL if biaya_jual is None else biaya_jual
    anggaran_biaya_jual = config.ANGGARAN_BIAYA_JUAL if anggaran_biaya_jual is None else anggaran_biaya_jual
    batas_biaya = config.BATAS_BIAYA if batas_biaya is None else batas_biaya
    tick = tuple(t.replace(".JK", "") for t in w["tickers"])
    sektor, nama = None, ()
    if cap_sektor < 1.0:
        peta = muat_sektor()
        nama = tuple(sorted({peta[t] for t in tick}))
        sektor = np.array([nama.index(peta[t]) for t in tick])
    return Problem(
        mu=w["mu"], cov=w["cov"], price=w["harga_beli"], D=D, K=K,
        sigma_max=w["sigma_max"][mult],
        cap=config.MAX_WEIGHT if K >= config.CAP_BERLAKU_MULAI_K else 1.0,
        lot=config.LOT_SIZE, rf=config.RISK_FREE, tickers=tick, label=label,
        w_min=w_min, sektor=sektor, nama_sektor=nama, cap_sektor=cap_sektor,
        biaya_beli=biaya_beli, biaya_jual=biaya_jual, anggaran_biaya_jual=anggaran_biaya_jual, batas_biaya=batas_biaya)
