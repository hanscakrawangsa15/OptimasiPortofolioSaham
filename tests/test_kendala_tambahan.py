"""Kendala opsional (bobot minimum, batas sektor, biaya transaksi): default mati dan hasil lama tidak berubah."""
import dataclasses
import os

import numpy as np
import pandas as pd
import pytest

import config
import eksperimen
from algorithms import de, ga, pso, sa
from algorithms.brute_force_k2 import brute_force_k2
from data import buat_problem, muat_jendela, muat_sektor
from decoder import decode_batch
from evaluasi import analisis, nilai_uji, rincian_kas
from parameter import kw_terpilih

MODUL = {"GA": ga, "PSO": pso, "SA": sa, "DE": de}


def _P(K=7, nama="kasus_tetap", **kw):
    return buat_problem(muat_jendela(nama), K, **kw)


# ------------------------------------------------------------------ pengaman: hasil lama tidak berubah
@pytest.mark.skipif(not os.path.exists(eksperimen.BERKAS), reason="fase2_hasil.csv belum dibuat")
def test_default_mereproduksi_fase2_bit_per_bit():
    df = pd.read_csv(eksperimen.BERKAS, float_precision="round_trip")      # baca desimal tanpa pembulatan
    rng = np.random.default_rng(0)
    cuplik = []
    for a in ("GA", "PSO", "DE"):                              # SA lambat: sedikit baris saja
        g = df[df.algoritma == a]
        cuplik += [g.iloc[i] for i in rng.choice(len(g), 5, replace=False)]
    cuplik += [df[df.algoritma == "SA"].iloc[i] for i in rng.choice(900, 2, replace=False)]
    for r in cuplik:
        P = buat_problem(muat_jendela(r["data"]), int(r["K"]))
        h = MODUL[r["algoritma"]].run(P, seed=int(r["seed"]), **kw_terpilih(r["algoritma"]))
        assert ";".join(map(str, h.lots)) == r["lots"] and h.R == r["R"], (r["algoritma"], r["data"], r["K"], r["seed"])


def test_problem_default_semua_kendala_baru_mati():
    P = _P(7)
    assert P.w_min == 0.0 and P.cap_sektor == 1.0 and P.biaya_beli == 0.0 and P.biaya_jual == 0.0 and P.sektor is None


# ------------------------------------------------------------------ bobot minimum (semi-kontinu)
@pytest.mark.parametrize("K", [2, 5, 7, 10])
@pytest.mark.parametrize("D", [5e6, 100e6])
def test_bobot_minimum_invarian(K, D):
    P = _P(K, D=D, w_min=0.05)
    X = np.random.default_rng(1).random((3000, P.n_genes))
    lots, w, kas = decode_batch(X, P)
    ada = lots > 0
    assert (w[ada] >= 0.05 - 1e-12).all()                      # saham yang dipegang tidak di bawah batas
    assert ((lots > 0).sum(1) <= K).all() and (w <= P.cap + 1e-9).all()
    assert ((lots * P.harga_lot).sum(1) <= P.D * (1 + 1e-12)).all() and (kas >= 0).all()
    assert np.allclose(w.sum(1) + kas, 1.0)


def test_bobot_minimum_menghilangkan_posisi_remah_dan_dana_pindah_ke_kas():
    P0, P1 = _P(10, D=100e6), _P(10, D=100e6, w_min=0.05)
    X = np.random.default_rng(2).random((500, P0.n_genes))
    l0, w0, k0 = decode_batch(X, P0)
    l1, w1, k1 = decode_batch(X, P1)
    assert ((l1 > 0).sum(1) <= (l0 > 0).sum(1)).all()
    assert (k1 >= k0 - 1e-12).all()


# ------------------------------------------------------------------ batas sektor
@pytest.mark.parametrize("K", [3, 7, 10])
def test_batas_sektor_invarian(K):
    P = _P(K, cap_sektor=0.4)
    X = np.random.default_rng(3).random((3000, P.n_genes))
    lots, w, kas = decode_batch(X, P)
    ids = np.unique(P.sektor)
    jumlah = np.stack([w[:, P.sektor == s].sum(1) for s in ids], axis=1)
    assert (jumlah <= 0.4 + 1e-9).all()
    assert ((lots > 0).sum(1) <= K).all() and (w <= P.cap + 1e-9).all() and (kas >= 0).all()
    assert np.allclose(w.sum(1) + kas, 1.0)


def test_batas_sektor_longgar_tidak_mengubah_apa_pun():
    X = np.random.default_rng(4).random((300, 85))
    a = decode_batch(X, _P(7))
    b = decode_batch(X, _P(7, cap_sektor=1.0))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_muat_sektor_urutan_sesuai_ticker():
    P = _P(7, cap_sektor=0.4)
    peta = muat_sektor()
    assert len(P.sektor) == P.n and all(peta[t] == P.nama_sektor[i] for t, i in zip(P.tickers, P.sektor))


# ------------------------------------------------------------------ biaya transaksi
def test_biaya_beli_dana_termasuk_biaya_tidak_melebihi_modal():
    P = _P(7, biaya_beli=0.0015)
    X = np.random.default_rng(5).random((3000, P.n_genes))
    lots, w, kas = decode_batch(X, P)
    assert ((lots * P.harga_lot).sum(1) * 1.0015 <= P.D * (1 + 1e-12)).all()
    assert (kas >= 0).all()
    assert np.allclose(w.sum(1) * 1.0015 + kas, 1.0)           # biaya hilang, sisanya kas yang berbunga r_f


def test_biaya_beli_layak_beli_ikut_biaya_dan_r_portofolio_sama_lebih_rendah():
    P0, P1 = _P(7), _P(7, biaya_beli=0.01)
    assert (P1.layak_beli <= P0.layak_beli).all()
    X = np.random.default_rng(6).random((200, P0.n_genes))
    from fitness import hitung
    lots, w, _ = decode_batch(X, P0)
    kas0 = 1.0 - w.sum(1)
    kas1 = 1.0 - w.sum(1) * 1.01                                  # portofolio SAMA, dengan biaya beli
    R0 = hitung(lots, w, kas0, P0)[0]
    R1 = hitung(lots, w, kas1, P1)[0]
    assert (R1 <= R0 + 1e-12).all()
    assert (R0 - R1 == pytest.approx(0.01 * w.sum(1) * P0.rf, abs=1e-12))


def test_nilai_uji_biaya_beli_dan_jual_konsisten_dengan_analisis_dalam_sampel():
    r_uji = muat_jendela("kasus_tetap")["return_uji"]
    P0, P1 = _P(5), _P(5, biaya_beli=0.0015, biaya_jual=0.0025)
    lots = ga.run(P0, seed=1).lots
    v0, v1 = nilai_uji(P0, lots, r_uji), nilai_uji(P1, lots, r_uji)
    assert v1[-1] < v0[-1] and np.allclose(v1[:-1] - v0[:-1], v1[0] - v0[0], atol=1e5)   # biaya beli: selisih awal; jual: hari terakhir
    a = analisis(P1, lots)
    assert a["kas"] == pytest.approx(1.0 - a["w"].sum() * 1.0015)
    r = rincian_kas(ga.run(P1, seed=1).x, P1)
    assert r["terpakai"] + r["biaya_transaksi"] + r["kas_akhir"] == pytest.approx(P1.D)


# ------------------------------------------------------------------ brute force K=2 dengan kendala baru
def test_brute_force_default_tidak_berubah_dan_kendala_menurunkan_optimum():
    P = _P(2, "jendela_3")
    dasar = brute_force_k2(P)["kas bebas"][0]
    assert dasar == pytest.approx(0.2817, abs=5e-5)
    assert brute_force_k2(dataclasses.replace(P, biaya_beli=0.01))["kas bebas"][0] < dasar
    assert brute_force_k2(dataclasses.replace(P, w_min=0.30))["kas bebas"][0] <= dasar + 1e-12


@pytest.mark.parametrize("modul", ["GA", "DE"])
def test_metaheuristik_tidak_melampaui_brute_force_dengan_kendala(modul):
    P = _P(2, "jendela_3", w_min=0.10, biaya_beli=0.0015)
    r_star = brute_force_k2(P)["kas bebas"][0]
    for s in range(3):
        r = MODUL[modul].run(P, seed=s)
        assert (not r.feasible) or r.R <= r_star + 1e-9


# ------------------------------------------------------------------ biaya jual ikut fungsi tujuan (biaya transaksi riil)
def test_biaya_jual_masuk_objektif_dan_tidak_mengubah_dekoder():
    from fitness import hitung
    P0, P1 = _P(7), _P(7, biaya_jual=0.0039)
    X = np.random.default_rng(8).random((300, P0.n_genes))
    a, b = decode_batch(X, P0), decode_batch(X, P1)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))                  # dekoder tidak peduli biaya jual
    R0 = hitung(*a, P0)[0]
    R1 = hitung(*b, P1)[0]
    w = a[1]
    assert np.allclose(R0 - R1, 0.0039 * (w * (1.0 + P0.mu)).sum(1), atol=1e-12)   # biaya = 0,39% dari nilai jual perkiraan


def test_analisis_dan_objektif_sama_bila_ada_biaya_beli_dan_jual():
    from fitness import hitung
    P = _P(5, biaya_beli=0.0019, biaya_jual=0.0039)
    r = ga.run(P, seed=2)
    A = analisis(P, r.lots)
    assert A["R"] == pytest.approx(r.R, abs=1e-9)
    assert A["R_saham"].sum() + A["R_kas"] - A["R_biaya_jual"] == pytest.approx(A["R"])
    assert A["R_biaya_jual"] > 0


def test_brute_force_memperhitungkan_biaya_jual():
    P = _P(2, "jendela_3")
    dasar = brute_force_k2(P)["kas bebas"][0]
    Pj = dataclasses.replace(P, biaya_jual=0.0039)
    r_star = brute_force_k2(Pj)["kas bebas"][0]
    assert r_star < dasar
    for s in range(3):
        r = ga.run(Pj, seed=s)
        assert (not r.feasible) or r.R <= r_star + 1e-9
    assert max(ga.run(Pj, seed=s).R for s in range(8)) >= r_star - 1e-9   # GA mencapai optimum sejati yang baru


# ------------------------------------------------------------------ (C7) total biaya transaksi: modal harus menutup biaya beli DAN biaya jual
FEE7 = dict(biaya_beli=0.0019, biaya_jual=0.0039, anggaran_biaya_jual=True)


def _biaya(P, lots):
    v = lots * P.harga_lot
    beli = P.biaya_beli * v.sum(1)
    jual = P.biaya_jual * (v * (1.0 + P.mu)).sum(1)
    return v.sum(1), beli, jual


def test_c7_default_mati():
    P = _P(7)
    assert P.anggaran_biaya_jual is False and P.batas_biaya is None


@pytest.mark.parametrize("K", [2, 5, 7, 10])
@pytest.mark.parametrize("D", [5e6, 100e6])
def test_c7a_modal_cukup_menutup_biaya_beli_dan_jual(K, D):
    P = _P(K, D=D, **FEE7)
    P0 = _P(K, D=D, biaya_beli=0.0019, biaya_jual=0.0039)
    X = np.random.default_rng(K).random((3000, P.n_genes))
    lots, w, kas = decode_batch(X, P)
    V, B_b, B_j = _biaya(P, lots)
    assert (V + B_b + B_j <= P.D + 1e-6).all()                                   # saham + biaya beli + biaya jual <= modal
    assert (kas * P.D >= B_j - 1e-6).all()                                       # kas setelah beli cukup membayar biaya jual
    assert ((lots > 0).sum(1) <= K).all() and (w <= P.cap + 1e-9).all() and (kas >= 0).all()
    lots0 = decode_batch(X, P0)[0]
    assert (lots <= lots0).all()                                                 # cadangan biaya jual hanya dapat mengurangi lot


def test_c7a_tanpa_biaya_jual_sama_dengan_tanpa_cadangan():
    P_a, P_b = _P(7, biaya_beli=0.0019, anggaran_biaya_jual=True), _P(7, biaya_beli=0.0019)
    X = np.random.default_rng(1).random((300, P_a.n_genes))
    assert all(np.array_equal(u, v) for u, v in zip(decode_batch(X, P_a), decode_batch(X, P_b)))


def test_layak_beli_memakai_biaya_semua_komponen():
    P0, P1 = _P(7, biaya_beli=0.0019, biaya_jual=0.0039), _P(7, **FEE7)
    assert (P1.layak_beli <= P0.layak_beli).all()
    k = 1 + P1.biaya_beli + P1.biaya_jual * (1 + P1.mu)
    assert (P1.layak_beli == (P1.harga_lot * k <= P1.D * P1.cap)).all()


@pytest.mark.parametrize("beta", [0.001, 0.003, 0.005])
def test_c7b_batas_total_biaya(beta):
    P = _P(10, D=100e6, **FEE7, batas_biaya=beta)
    X = np.random.default_rng(2).random((2000, P.n_genes))
    lots, w, kas = decode_batch(X, P)
    V, B_b, B_j = _biaya(P, lots)
    assert (B_b + B_j <= beta * P.D + 1e-6).all()
    assert ((lots > 0).sum(1) <= P.K).all() and (w <= P.cap + 1e-9).all() and (V + B_b + B_j <= P.D + 1e-6).all()


def test_c7b_batas_longgar_tidak_mengubah_apa_pun():
    X = np.random.default_rng(3).random((300, 85))
    a = decode_batch(X, _P(7, **FEE7))
    b = decode_batch(X, _P(7, **FEE7, batas_biaya=1.0))
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_c7b_batas_ketat_mengurangi_dana_terinvestasi():
    X = np.random.default_rng(4).random((500, 85))
    investasi = lambda P: (decode_batch(X, P)[0] * P.harga_lot).sum(1).mean()
    assert investasi(_P(10, D=100e6, **FEE7, batas_biaya=0.002)) < investasi(_P(10, D=100e6, **FEE7))


def test_brute_force_k2_memenuhi_c7():
    P = _P(2, "jendela_3", **FEE7)
    r_star = brute_force_k2(P)["kas bebas"][0]
    assert r_star <= brute_force_k2(_P(2, "jendela_3", biaya_beli=0.0019, biaya_jual=0.0039))["kas bebas"][0] + 1e-12
    for s in range(4):
        r = ga.run(P, seed=s)
        lots = r.lots[None, :]
        V, B_b, B_j = _biaya(P, lots)
        assert V[0] + B_b[0] + B_j[0] <= P.D + 1e-6
        assert (not r.feasible) or r.R <= r_star + 1e-9
    assert max(ga.run(P, seed=s).R for s in range(8)) >= r_star - 1e-9


def test_brute_force_k2_dengan_batas_biaya_ketat():
    P = _P(2, "jendela_3", **FEE7, batas_biaya=0.0015)
    r_star = brute_force_k2(P)["kas bebas"][0]
    assert r_star < brute_force_k2(_P(2, "jendela_3", **FEE7))["kas bebas"][0]
    for s in range(4):
        r = ga.run(P, seed=s)
        _, B_b, B_j = _biaya(P, r.lots[None, :])
        assert B_b[0] + B_j[0] <= 0.0015 * P.D + 1e-6 and ((not r.feasible) or r.R <= r_star + 1e-9)
