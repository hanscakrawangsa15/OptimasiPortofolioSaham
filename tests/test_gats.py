"""Tes hybrid Genetic Algorithm + Tabu Search (GATS)."""
import numpy as np
import pytest

import config
from algorithms import ga, gats
from algorithms.brute_force_k2 import brute_force_k2
from data import buat_problem, muat_jendela

FEE = dict(biaya_beli=0.0019, biaya_jual=0.0039)


def _P(K=7, nama="kasus_tetap", **kw):
    return buat_problem(muat_jendela(nama), K, **kw)


# ------------------------------------------------------------------ antarmuka sama dengan algoritma lain
@pytest.mark.parametrize("fee", [{}, FEE])
def test_anggaran_tepat_riwayat_kendala_dan_reprodusibel(fee):
    P = _P(7, **fee)
    a, b = gats.run(P, seed=5), gats.run(P, seed=5)
    assert a.n_eval == config.BUDGET_EVAL
    assert len(a.history) == config.BUDGET_EVAL // config.HISTORY_STEP
    assert a.R == b.R and np.array_equal(a.lots, b.lots)
    assert a.feasible and (a.lots > 0).sum() <= P.K
    assert (a.lots * P.harga_lot / P.D).max() <= P.cap + 1e-9
    assert (a.lots * P.harga_lot * (1 + P.biaya_beli)).sum() <= P.D + 1e-6


@pytest.mark.parametrize("budget", [137, 1000, 2003])
def test_anggaran_tepat_untuk_ukuran_tak_lazim(budget):
    r = gats.run(_P(5), budget=budget, seed=1)
    assert r.n_eval == budget


def test_seed_berbeda_hasil_berbeda_dan_trace_tidak_mengubah_hasil():
    P = _P(5)
    a, c = gats.run(P, seed=3), gats.run(P, seed=4)
    t = gats.run(P, seed=3, trace=True)
    assert t.R == a.R and np.array_equal(t.lots, a.lots) and not np.array_equal(a.x, c.x)


def test_semai_bawaan_proporsi_config():
    assert gats.GATS_PARAM["n_seed"] is None
    P = _P(5)
    a = gats.run(P, budget=2000, seed=1)
    b = gats.run(P, budget=2000, seed=1, n_seed=config.n_semai(gats.GATS_PARAM["pop"]))
    assert a.R == b.R and np.array_equal(a.x, b.x)
    assert not np.array_equal(a.x, gats.run(P, budget=2000, seed=1, n_seed=0).x)


# ------------------------------------------------------------------ komponen tabu search
def test_daftar_tabu_panjang_9_dan_gerakan_balik_dilarang():
    t = gats.DaftarTabu(9)
    for i in range(12):
        t.tambah(("swap", i, i + 100))
    assert len(t) == 9 and not t.terlarang(("swap", 0, 100)) and t.terlarang(("swap", 11, 111))   # 3 tertua keluar
    t.kosongkan()
    assert len(t) == 0


def test_kunci_balik():
    assert gats.balik(("swap", 3, 8)) == ("swap", 8, 3)
    assert gats.balik(("bobot", 1, 2)) == ("bobot", 2, 1)
    assert gats.balik(("kas", 1)) == ("kas", -1)


def test_tetangga_menghormati_kardinalitas_dan_domain():
    P = _P(5)
    rng = np.random.default_rng(0)
    x = rng.random(P.n_genes)
    from decoder import decode_batch
    for _ in range(200):
        y, kunci, balik = gats.tetangga(x, P, rng, gats.GATS_PARAM, pin=np.zeros(P.n, bool))
        assert y.shape == x.shape and y.min() >= 0.0 and y.max() <= 1.0
        assert (decode_batch(y[None], P)[0] > 0).sum() <= P.K
        assert balik == gats.balik(kunci)


def test_tabu_search_tidak_pernah_memburukkan_solusi_awal():
    P = _P(7, **FEE)
    from fitness import Evaluator, deb_better
    rng = np.random.default_rng(2)
    ev = Evaluator(P, 3000)
    x0 = rng.random(P.n_genes)
    R, s, v = ev.evaluate(x0)
    x, Rb, sb, vb, info = gats.tabu_search(x0, float(R[0]), float(s[0]), float(v[0]), P, ev, rng, gats.GATS_PARAM,
                                           np.zeros(P.n), iter_maks=40)
    assert not deb_better((float(R[0]), float(v[0])), (Rb, vb))              # hasil TS >= awal menurut Deb
    assert info["iterasi"] == 40 or ev.n_eval >= ev.budget
    assert ev.n_eval <= ev.budget


def test_tabu_search_berhenti_tepat_di_anggaran():
    P = _P(5)
    from fitness import Evaluator
    rng = np.random.default_rng(3)
    ev = Evaluator(P, 50)
    x0 = rng.random(P.n_genes)
    R, s, v = ev.evaluate(x0)
    gats.tabu_search(x0, float(R[0]), float(s[0]), float(v[0]), P, ev, rng, gats.GATS_PARAM, np.zeros(P.n), iter_maks=10**9)
    assert ev.n_eval == 50


def test_diversifikasi_restart_terjadi_bila_stagnan():
    P = _P(7)
    from fitness import Evaluator
    rng = np.random.default_rng(4)
    ev = Evaluator(P, 6000)
    x0 = gats.run(P, budget=1000, seed=0).x
    R, s, v = ev.evaluate(x0)
    prm = {**gats.GATS_PARAM, "restart_tanpa_perbaikan": 3}
    _, _, _, _, info = gats.tabu_search(x0, float(R[0]), float(s[0]), float(v[0]), P, ev, rng, prm, np.zeros(P.n), iter_maks=60)
    assert info["restart"] >= 1


# ------------------------------------------------------------------ jejak: TS benar-benar dipanggil dan tidak memburukkan
def test_trace_mencatat_panggilan_ts_yang_tidak_memburukkan():
    t = gats.run(_P(7), budget=4000, seed=2, trace=True).trace
    assert len(t["ts_n_eval"]) >= 1
    assert (np.array(t["ts_R_sesudah"]) >= np.array(t["ts_R_sebelum"]) - 1e-12).all() or \
        (np.array(t["ts_viol_sesudah"]) <= np.array(t["ts_viol_sebelum"]) + 1e-12).all()
    assert t["R"].shape[1] == gats.GATS_PARAM["pop"]


# ------------------------------------------------------------------ kebenaran terhadap optimum sejati
@pytest.mark.parametrize("fee", [{}, FEE])
def test_tidak_melampaui_optimum_k2_dan_dapat_mencapainya(fee):
    P = _P(2, "jendela_3", **fee)
    r_star = brute_force_k2(P)["kas bebas"][0]
    hasil = [gats.run(P, seed=s) for s in range(6)]
    assert all((not r.feasible) or r.R <= r_star + 1e-9 for r in hasil)
    assert max(r.R for r in hasil) >= r_star - 1e-9


# ------------------------------------------------------------------ jejak daftar tabu (untuk visualisasi)
def _ts_dari_elit(P, seed=0, budget=4000, iter_maks=40, jejak=None, **ubah):
    from fitness import Evaluator
    x0 = gats.run(P, budget=800, seed=seed).x
    ev = Evaluator(P, budget)
    rng = np.random.default_rng(seed + 100)
    R, s, v = ev.evaluate(x0)
    prm = {**gats.GATS_PARAM, **ubah}
    hasil = gats.tabu_search(x0, float(R[0]), float(s[0]), float(v[0]), P, ev, rng, prm, np.zeros(P.n), iter_maks, jejak=jejak)
    return hasil, ev


def test_jejak_tidak_mengubah_hasil_tabu_search():
    P = _P(7, **FEE)
    (x1, R1, s1, v1, i1), ev1 = _ts_dari_elit(P)
    (x2, R2, s2, v2, i2), ev2 = _ts_dari_elit(P, jejak=[])
    assert np.array_equal(x1, x2) and R1 == R2 and i1 == i2 and ev1.n_eval == ev2.n_eval


def test_jejak_mencatat_tiap_iterasi_dan_daftar_tabu_maksimal_9():
    P = _P(7, **FEE)
    j = []
    (_, _, _, _, info), _ = _ts_dari_elit(P, jejak=j, iter_maks=30)
    it = [e for e in j if e["jenis"] == "iterasi"]
    assert len(it) == info["iterasi"] == 30
    assert [e["iterasi"] for e in it] == list(range(1, 31))
    assert all(len(e["tabu"]) <= gats.GATS_PARAM["tabu_tenure"] for e in it)
    iterasi_restart = [e["iterasi"] for e in j if e["jenis"] == "restart"]
    sejak = 30 - (iterasi_restart[-1] if iterasi_restart else 0)                        # iterasi sejak daftar terakhir dikosongkan
    assert len(it[-1]["tabu"]) == min(sejak, gats.GATS_PARAM["tabu_tenure"])
    assert all(e["R_terbaik"] >= e["R_terbaik_sebelum"] - 1e-12 for e in it)
    for e in it:
        assert e["gerakan"][0] in ("swap", "bobot", "kas") and gats.balik(e["gerakan"]) == e["tabu"][-1]   # yang dilarang = kebalikannya
        assert e["dilewati"] >= 0 and isinstance(e["aspirasi"], bool)
    rb = [e["R_terbaik"] for e in it]
    assert (np.diff(rb) >= -1e-12).all()                                                # R terbaik tak pernah turun


def test_jejak_mencatat_restart():
    P = _P(7)
    j = []
    _ts_dari_elit(P, jejak=j, iter_maks=60, restart_tanpa_perbaikan=3)
    r = [e for e in j if e["jenis"] == "restart"]
    assert len(r) >= 1 and {"masuk", "keluar", "iterasi"} <= set(r[0])
    assert all(len(e["tabu"]) == 0 for e in r)                                          # daftar tabu dikosongkan saat restart
