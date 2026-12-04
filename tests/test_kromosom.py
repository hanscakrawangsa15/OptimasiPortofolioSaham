"""Pemecahan kromosom langkah demi langkah: harus identik dengan dekoder dan bukti kendala hold by construction."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest

import kromosom
from algorithms import ga, gats
from data import buat_problem, muat_jendela
from decoder import decode_batch

FEE = dict(biaya_beli=0.0019, biaya_jual=0.0039)


def _P(K=7, **kw):
    return buat_problem(muat_jendela("kasus_tetap"), K, **kw)


@pytest.mark.parametrize("K", [2, 5, 7, 10])
@pytest.mark.parametrize("fee", [{}, FEE])
def test_pecah_sama_dengan_dekoder(K, fee):
    P = _P(K, **fee)
    rng = np.random.default_rng(K)
    for x in rng.random((200, P.n_genes)):
        h = kromosom.pecah_kromosom(x, P)
        lots, w, kas = decode_batch(x[None], P)
        assert np.array_equal(h["lot"], lots[0]) and np.allclose(h["bobot_akhir"], w[0]) and h["kas"] == pytest.approx(kas[0])


def test_langkah_langkah_konsisten():
    P = _P(7, **FEE)
    x = np.random.default_rng(3).random(P.n_genes)
    h = kromosom.pecah_kromosom(x, P)
    N = P.n
    assert h["kunci"].shape == h["mentah"].shape == (N,) and 0.0 <= h["g0"] <= 1.0
    assert h["terpilih"].sum() <= P.K and (h["terpilih"] <= h["kandidat"]).all()
    assert h["rasio"][h["terpilih"]].sum() == pytest.approx(1.0) and (h["rasio"][~h["terpilih"]] == 0).all()
    assert h["bobot_awal"].sum() == pytest.approx(1.0 - h["g0"])
    assert (h["bobot_cap"] <= P.cap + 1e-9).all() and h["bobot_cap"].sum() <= h["bobot_awal"].sum() + 1e-12
    # kunci terpilih >= kunci kandidat yang tidak terpilih (K kunci terbesar)
    if (h["kandidat"] & ~h["terpilih"]).any():
        assert h["kunci"][h["terpilih"]].min() >= h["kunci"][h["kandidat"] & ~h["terpilih"]].max() - 1e-12
    # lot = lantai dari bobot yang sudah dipotong cap, dengan biaya beli
    assert np.array_equal(h["lot"], np.floor(h["bobot_cap"] * P.D / (P.harga_lot * (1 + P.biaya_beli))).astype(int))


def test_rekonsiliasi_modal_dan_kendala_dihormati():
    P = _P(10, **FEE)
    for s in range(30):
        x = np.random.default_rng(s).random(P.n_genes)
        h = kromosom.pecah_kromosom(x, P)
        r = h["rincian_dana"]
        assert r["saham"] + r["fee_beli"] + r["kas_sengaja"] + r["kas_cap"] + r["kas_pembulatan"] == pytest.approx(P.D)
        assert min(r.values()) >= -1e-6
        assert all(h["kendala"].values()), h["kendala"]


def test_kendala_dilaporkan_dan_risiko_dihitung():
    P = _P(7, **FEE)
    r = ga.run(P, budget=2000, seed=0)
    h = kromosom.pecah_kromosom(r.x, P)
    assert h["sigma"] == pytest.approx(r.sigma) and h["R"] == pytest.approx(r.R)
    assert h["kendala"]["risiko sigma <= sigma_max"] == (r.sigma <= P.sigma_max)
    assert set(h["kendala"]) >= {"saham <= K", "bobot <= cap", "dana + biaya <= modal", "kas >= 0", "lot bulat >= 0", "risiko sigma <= sigma_max"}


def test_bentuk_linear_fungsi_tujuan():
    """R = r_f + sum_i w_i a_i dengan a_i = mu_i (1 - f_j) - f_j - (1 + f_b) r_f."""
    P = _P(7, **FEE)
    h = kromosom.pecah_kromosom(ga.run(P, budget=2000, seed=1).x, P)
    a = P.mu * (1 - P.biaya_jual) - P.biaya_jual - (1 + P.biaya_beli) * P.rf
    assert P.rf + (h["bobot_akhir"] * a).sum() == pytest.approx(h["R"], abs=1e-12)


# ------------------------------------------------------------------ gambar (hanya memastikan dapat dibuat)
def test_gambar_pecah_dan_operator_dan_tabu():
    import matplotlib.pyplot as plt
    import visualisasi as viz
    P = _P(7, **FEE)
    x = ga.run(P, budget=2000, seed=0).x
    fig = viz.plot_pecah_kromosom(kromosom.pecah_kromosom(x, P), P)
    assert len(fig.axes) >= 6
    plt.close(fig)
    rng = np.random.default_rng(0)
    p1, p2 = rng.random(P.n_genes), rng.random(P.n_genes)
    demo = kromosom.demo_operator_ga(p1, p2, P, rng)
    assert {"induk1", "induk2", "anak_sbx", "anak_mutasi", "gen_dimutasi", "tukar_kunci"} <= set(demo)
    assert demo["anak_mutasi"].min() >= 0.0 and demo["anak_mutasi"].max() <= 1.0
    fig = viz.plot_operator_ga(demo, P)
    plt.close(fig)
    j = []
    from fitness import Evaluator
    ev = Evaluator(P, 3000)
    R, s, v = ev.evaluate(x)
    gats.tabu_search(x, float(R[0]), float(s[0]), float(v[0]), P, ev, rng, gats.GATS_PARAM, np.zeros(P.n), 25, jejak=j)
    fig = viz.plot_tabu(j, P)
    assert len(fig.axes) >= 3
    plt.close(fig)


def test_demo_operator_sbx_dan_mutasi_sesuai_rumus():
    P = _P(7)
    rng = np.random.default_rng(5)
    p1, p2 = rng.random(P.n_genes), rng.random(P.n_genes)
    d = kromosom.demo_operator_ga(p1, p2, P, np.random.default_rng(9), p_swap=1.0)
    # SBX: rata-rata dua anak = rata-rata dua induk (sebelum dipotong ke [0,1])
    raw = d["anak_sbx_mentah"]
    assert np.allclose(raw[0] + raw[1], p1 + p2)
    assert d["tukar_kunci"] is not None and len(d["tukar_kunci"]) == 2           # pasangan (keluar, masuk) saham
    changed = set(np.where(~np.isclose(d["anak_mutasi"], d["anak_sbx"]))[0].tolist())
    assert changed <= set(d["gen_dimutasi"].tolist()) | set(d["tukar_kunci"])          # hanya gen termutasi dan kunci yang ditukar berubah
    a, b = d["tukar_kunci"]
    assert d["anak_mutasi"][a] == pytest.approx(d["anak_sbx"][b]) and d["anak_mutasi"][b] == pytest.approx(d["anak_sbx"][a])


# ------------------------------------------------------------------ mutasi Gaussian (visualisasi tersendiri)
def test_demo_mutasi_gaussian_hanya_gen_bobot_dan_kas():
    P = _P(7)
    N = P.n
    rng = np.random.default_rng(1)
    x = rng.random(P.n_genes)
    d = kromosom.demo_mutasi_gaussian(x, P, np.random.default_rng(2), laju_mut=6.0)
    assert (d["gen"] >= N).all() and (d["gen"] <= 2 * N).all()                 # kunci (0..N-1) tidak pernah dimutasi Gaussian
    changed = set(np.where(~np.isclose(d["sesudah"], d["sebelum"]))[0].tolist())
    assert changed <= set(d["gen"].tolist())
    assert d["sesudah"].min() >= 0.0 and d["sesudah"].max() <= 1.0
    assert d["peluang_gen"] == pytest.approx(6.0 / N) and d["jumlah_diharapkan"] == pytest.approx(6.0 * (N + 1) / N)
    assert len(d["eps"]) == len(d["gen"]) and np.allclose(d["sesudah"][d["gen"]], np.clip(d["sebelum"][d["gen"]] + d["eps"], 0, 1))


def test_demo_mutasi_gaussian_minimal_paksa_dan_distribusi_eps():
    P = _P(7)
    x = np.random.default_rng(3).random(P.n_genes)
    d = kromosom.demo_mutasi_gaussian(x, P, np.random.default_rng(4), laju_mut=0.0, minimal=4)       # peluang nol tapi didemokan
    assert len(d["gen"]) == 4 and len(set(d["gen"].tolist())) == 4
    eps = np.concatenate([kromosom.demo_mutasi_gaussian(x, P, np.random.default_rng(s), sigma_mut=0.1, laju_mut=30.0)["eps"] for s in range(200)])
    assert abs(eps.mean()) < 0.01 and abs(eps.std() - 0.1) < 0.01                                   # eps ~ N(0, 0,1^2)


def test_gambar_mutasi_gaussian():
    import matplotlib.pyplot as plt
    import visualisasi as viz
    P = _P(7, **FEE)
    x = ga.run(P, budget=2000, seed=0).x
    d = kromosom.demo_mutasi_gaussian(x, P, np.random.default_rng(5), laju_mut=5.0, minimal=3)
    fig = viz.plot_mutasi_gaussian(d, P)
    assert len(fig.axes) >= 4
    plt.close(fig)


def test_pecah_memuat_rincian_biaya_dan_status_c7():
    P = _P(10, D=100e6, **FEE, anggaran_biaya_jual=True, batas_biaya=0.003)
    for s in range(20):
        x = np.random.default_rng(s).random(P.n_genes)
        h = kromosom.pecah_kromosom(x, P)
        lots, w, kas = decode_batch(x[None], P)
        assert np.array_equal(h["lot"], lots[0])
        b = h["biaya"]
        assert b["beli"] + b["jual_perkiraan"] == pytest.approx(b["total"])
        assert b["total"] <= 0.003 * P.D + 1e-6                                     # C7b
        assert h["rincian_dana"]["saham"] + b["beli"] + b["jual_perkiraan"] <= P.D + 1e-6   # C7a
        assert b["kas_setelah_beli"] >= b["jual_perkiraan"] - 1e-6
        r = h["rincian_dana"]
        assert sum(r.values()) == pytest.approx(P.D) and min(r.values()) >= -1e-6
        assert h["kendala"]["modal >= saham + biaya beli + biaya jual (C7a)"] and h["kendala"]["total biaya <= batas (C7b)"]


def test_pecah_tanpa_c7_tidak_menambah_kendala_c7():
    h = kromosom.pecah_kromosom(np.random.default_rng(0).random(85), _P(7, **FEE))
    assert not any("C7" in k for k in h["kendala"])
