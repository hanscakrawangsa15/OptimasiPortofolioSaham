"""Definisi masalah optimasi dan hasil satu run."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Problem:
    mu: np.ndarray            # (N,) return tahunan (return sederhana)
    cov: np.ndarray           # (N,N) kovarians tahunan
    price: np.ndarray         # (N,) harga raw (tanpa penyesuaian) pada hari beli
    D: float                  # modal (Rp)
    K: int                    # batas jumlah saham
    sigma_max: float          # batas volatilitas portofolio
    cap: float = 1.0          # batas bobot per saham; 1.0 = tanpa batas (K < 7)
    lot: int = 100
    rf: float = 0.05
    tickers: tuple = ()
    label: str = ""
    w_min: float = 0.0        # bobot minimum saham yang dipegang (semi-kontinu); 0 = mati
    sektor: np.ndarray = None  # (N,) indeks sektor tiap saham; None = tanpa batas sektor
    nama_sektor: tuple = ()
    cap_sektor: float = 1.0   # batas total bobot per sektor; 1.0 = mati
    biaya_beli: float = 0.0   # biaya beli (pecahan nilai transaksi)
    biaya_jual: float = 0.0   # biaya jual saat akhir periode uji
    anggaran_biaya_jual: bool = False   # (C7a) anggaran dana juga menyisihkan biaya jual perkiraan
    batas_biaya: float = None           # (C7b) total biaya transaksi <= batas_biaya x D; None = mati

    @property
    def n(self) -> int:                 # jumlah saham N
        return len(self.mu)

    @property
    def n_genes(self) -> int:           # panjang kromosom = 2N+1
        return 2 * self.n + 1

    @property
    def harga_lot(self) -> np.ndarray:  # biaya 1 lot tiap saham (Rp)
        return self.lot * self.price

    @property
    def faktor_dana(self) -> np.ndarray:  # dana per rupiah nilai saham: 1 + f_b (+ f_j (1 + mu_i) bila C7a aktif)
        tambahan = self.biaya_jual * (1.0 + self.mu) if self.anggaran_biaya_jual else 0.0
        return np.full(self.n, 1.0 + self.biaya_beli) + tambahan

    @property
    def faktor_biaya(self) -> np.ndarray:  # total biaya transaksi per rupiah nilai saham: f_b + f_j (1 + mu_i)
        return self.biaya_beli + self.biaya_jual * (1.0 + self.mu)

    @property
    def layak_beli(self) -> np.ndarray:  # saham yang 1 lot-nya beserta biaya muat dalam D x cap
        return self.harga_lot * self.faktor_dana <= self.D * self.cap

    @property
    def vol(self) -> np.ndarray:        # volatilitas tahunan tiap saham
        return np.sqrt(np.diag(self.cov))


@dataclass
class Result:
    lots: np.ndarray          # (N,) lot terbaik (bilangan bulat)
    R: float                  # return ekspektasi (in-sample)
    sigma: float              # volatilitas portofolio
    viol: float               # max(0, sigma - sigma_max); 0 bila layak
    feasible: bool
    history: list             # [(n_eval, R terbaik yang layak)] tiap HISTORY_STEP evaluasi
    n_eval: int
    seconds: float
    seed: int
    x: np.ndarray = None      # kromosom terbaik
    n_eval_best: int = 0      # evaluasi ke-berapa solusi terbaik ditemukan
    status: str = ""
    trace: dict = None        # jejak per generasi/iterasi (opsional, untuk visualisasi proses)
