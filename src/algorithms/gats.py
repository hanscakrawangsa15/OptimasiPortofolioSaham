"""Hybrid Genetic Algorithm + Tabu Search (memetik) untuk kromosom portofolio 2N+1.

GA menjelajah ruang global (turnamen, SBX, mutasi Gaussian, mutasi tukar kunci, elitisme). Tiap `ts_tiap` generasi,
`ts_elit` individu terbaik diperbaiki oleh Tabu Search (Lamarckian: hasilnya menggantikan individu itu).

Tabu Search mengikuti Garcia, Guijarro, dan Oliver (2018, Neural Computing and Applications 30:2625-2641):
  - jumlah tetangga per iterasi = kardinalitas K,
  - daftar tabu memuat 9 transformasi terakhir dan melarang gerakan baliknya,
  - kriteria aspirasi: gerakan tabu diizinkan bila menghasilkan solusi lebih baik dari yang terbaik,
  - intensifikasi: pencarian terbatas pada `ts_iter` iterasi di sekitar solusi menjanjikan; memori frekuensi
    beruntun menahan saham yang sudah lama bertahan agar tidak dikeluarkan,
  - diversifikasi restart: bila tak ada perbaikan, saham yang paling jarang dipakai dipaksa masuk dan pencarian
    diulang dari titik baru itu.
Semua evaluasi melewati Evaluator yang sama (anggaran 20.000 evaluasi, dibagi antara GA dan TS).
"""
import time
from collections import deque

import numpy as np

import config
from algorithms.ga import mutasi_swap, sbx, turnamen
from decoder import bobot_target, decode_batch, init_population
from fitness import Evaluator, deb_better, deb_rank, deb_urut

GATS_PARAM = dict(
    # GA (populasi 50 seperti di paper)
    pop=50, turnamen=3, p_sbx=0.9, eta=15.0, sigma_mut=0.1, laju_mut=1.0, p_swap=0.2, elitisme=2, n_seed=None,
    # Tabu Search
    ts_tiap=5,                    # TS dijalankan tiap ts_tiap generasi GA
    ts_elit=1,                    # banyak individu elit yang diperbaiki TS
    ts_iter=20,                   # iterasi TS per panggilan (intensifikasi; paper membatasi 100)
    tabu_tenure=9,                # 9 transformasi terakhir (paper)
    ts_p_swap=0.6, ts_p_bobot=0.3, ts_sigma=0.1,   # komposisi gerakan tetangga; sisanya = ubah gen kas
    ts_pin=10,                    # saham bertahan >= ts_pin iterasi beruntun tidak dikeluarkan (intensifikasi)
    restart_tanpa_perbaikan=8,    # iterasi tanpa perbaikan sebelum diversifikasi restart
)


class DaftarTabu:
    """Daftar tabu berukuran tetap: hanya `tenure` transformasi terakhir yang diingat."""

    def __init__(self, tenure):
        self._d = deque(maxlen=int(tenure))

    def tambah(self, atribut):
        self._d.append(atribut)

    def terlarang(self, atribut):
        return atribut in self._d

    def kosongkan(self):
        self._d.clear()

    def __len__(self):
        return len(self._d)


def balik(kunci):
    """Atribut gerakan kebalikannya (yang dilarang setelah gerakan dijalankan)."""
    jenis = kunci[0]
    if jenis == "swap":
        return ("swap", kunci[2], kunci[1])
    if jenis == "bobot":
        return ("bobot", kunci[2], kunci[1])
    return ("kas", -kunci[1])


def tetangga(x, P, rng, prm, pin):
    """Satu tetangga x. Mengembalikan (y, kunci_gerakan, kunci_balik)."""
    N = P.n
    pilih = bobot_target(x[None, :], P)[0][0]
    sel = np.where(pilih)[0]
    tak = np.where(P.layak_beli & ~pilih)[0]
    y = x.copy()
    u = rng.random()
    if u < prm["ts_p_swap"] and len(sel) and len(tak):
        boleh = sel[~pin[sel]] if (~pin[sel]).any() else sel          # saham beruntun lama tidak dikeluarkan
        a, b = int(rng.choice(boleh)), int(rng.choice(tak))
        y[a], y[b] = x[b], x[a]                                       # tukar kunci
        y[N + b], y[N + a] = x[N + a], x[N + b]                       # saham masuk mewarisi bobot mentah saham keluar
        kunci = ("swap", a, b)
    elif u < prm["ts_p_swap"] + prm["ts_p_bobot"] and len(sel) >= 2:
        i, j = rng.choice(sel, size=2, replace=False)
        wi, wj = y[N + i], y[N + j]
        delta = float(rng.normal(0.0, prm["ts_sigma"]))
        delta = float(np.clip(delta, max(-wi, wj - 1.0), min(1.0 - wi, wj)))
        y[N + i], y[N + j] = wi + delta, wj - delta
        kunci = ("bobot", int(i), int(j)) if delta >= 0 else ("bobot", int(j), int(i))   # (penerima, pemberi)
    else:
        delta = float(rng.normal(0.0, prm["ts_sigma"]))
        y[-1] = y[-1] + delta
        kunci = ("kas", 1 if delta >= 0 else -1)
    return np.clip(y, 0.0, 1.0), kunci, balik(kunci)


def tabu_search(x0, R0, s0, v0, P, ev, rng, prm, mem_frekuensi, iter_maks, jejak=None):
    """Tabu Search dari x0. Mengembalikan (x_terbaik, R, sigma, viol, info); tidak pernah lebih buruk dari x0.

    jejak: bila berupa list, tiap iterasi dan restart dicatat (untuk visualisasi); tidak mengubah hasil pencarian."""
    x, Rc, vc = x0.copy(), R0, v0
    terbaik = (x0.copy(), R0, s0, v0)
    tabu = DaftarTabu(prm["tabu_tenure"])
    beruntun = np.zeros(P.n)
    tanpa, iterasi, restart = 0, 0, 0
    while iterasi < iter_maks and ev.n_eval < ev.budget:
        pilih = bobot_target(x[None, :], P)[0][0]
        beruntun = np.where(pilih, beruntun + 1, 0.0)                 # memori frekuensi beruntun
        mem_frekuensi += pilih                                        # memori frekuensi total (jangka panjang)
        pin = beruntun >= prm["ts_pin"]
        nb = int(min(max(2, P.K), ev.budget - ev.n_eval))             # tetangga per iterasi = K (paper)
        cand = [tetangga(x, P, rng, prm, pin) for _ in range(nb)]
        Y = np.array([c[0] for c in cand])
        R, s, v = ev.evaluate(Y)
        pilihan, dilewati, aspirasi = None, 0, False
        urut = deb_urut(R, v)
        for peringkat, j in enumerate(urut):
            larang = tabu.terlarang(cand[j][1])
            if not larang or deb_better((R[j], v[j]), (terbaik[1], terbaik[3])):   # aspirasi
                pilihan, dilewati, aspirasi = int(j), peringkat, bool(larang)
                break
        if pilihan is None:
            pilihan, dilewati = int(urut[0]), len(urut)
        x, Rc, vc = Y[pilihan], float(R[pilihan]), float(v[pilihan])
        tabu.tambah(cand[pilihan][2])
        R_sebelum_terbaik = terbaik[1]
        if deb_better((Rc, vc), (terbaik[1], terbaik[3])):
            terbaik = (x.copy(), Rc, float(s[pilihan]), vc)
            tanpa = 0
        else:
            tanpa += 1
        iterasi += 1
        if jejak is not None:
            jejak.append(dict(jenis="iterasi", iterasi=iterasi, gerakan=cand[pilihan][1], tabu=list(tabu._d), dilewati=dilewati,
                              aspirasi=aspirasi, n_tetangga=nb, R=Rc, viol=vc, R_terbaik=terbaik[1], R_terbaik_sebelum=R_sebelum_terbaik,
                              menang=bool(tanpa == 0)))
        if tanpa >= prm["restart_tanpa_perbaikan"] and ev.n_eval < ev.budget:   # diversifikasi restart
            pilih = bobot_target(x[None, :], P)[0][0]
            sel = np.where(pilih)[0]
            tak = np.where(P.layak_beli & ~pilih)[0]
            if len(sel) and len(tak):
                jarang = tak[mem_frekuensi[tak] == mem_frekuensi[tak].min()]
                b, a = int(rng.choice(jarang)), int(rng.choice(sel))
                y = x.copy()
                y[a], y[b] = x[b], x[a]
                y[P.n + b], y[P.n + a] = x[P.n + a], x[P.n + b]
                R, s, v = ev.evaluate(y)
                x, Rc, vc = y, float(R[0]), float(v[0])
                if deb_better((Rc, vc), (terbaik[1], terbaik[3])):
                    terbaik = (x.copy(), Rc, float(s[0]), vc)
                if jejak is not None:
                    jejak.append(dict(jenis="restart", iterasi=iterasi, masuk=b, keluar=a, R=Rc, viol=vc, tabu=[]))
            tabu.kosongkan()
            beruntun[:] = 0.0
            tanpa = 0
            restart += 1
    return terbaik[0], terbaik[1], terbaik[2], terbaik[3], dict(iterasi=iterasi, restart=restart)


def run(P, budget=config.BUDGET_EVAL, seed=0, trace=False, **kw):
    """Satu run GA-TS. trace=True menyimpan keadaan populasi tiap generasi dan catatan tiap panggilan TS."""
    prm = {**GATS_PARAM, **kw}
    rng = np.random.default_rng(seed)
    ev = Evaluator(P, budget)
    t0 = time.perf_counter()
    n, N, E = int(prm["pop"]), P.n, int(prm["elitisme"])
    frek = np.zeros(N)
    kunci = ("R", "sigma", "viol", "g0", "kas", "n_unik", "lots_terbaik")
    rec = {k: [] for k in kunci} if trace else None
    ts_log = {k: [] for k in ("ts_n_eval", "ts_R_sebelum", "ts_R_sesudah", "ts_viol_sebelum", "ts_viol_sesudah", "ts_restart")}

    def catat(pop, R, s, v):
        if rec is None:
            return
        lots, _, kas = decode_batch(pop, P)
        rec["R"].append(R.copy()); rec["sigma"].append(s.copy()); rec["viol"].append(v.copy())
        rec["g0"].append(np.clip(pop[:, -1], 0.0, 1.0)); rec["kas"].append(kas)
        rec["n_unik"].append(len({tuple(np.where(l > 0)[0]) for l in lots}))
        rec["lots_terbaik"].append(lots[deb_urut(R, v)[0]])

    def perbaiki(idx, iter_maks):
        """TS pada individu idx; hasilnya menggantikannya (Lamarckian)."""
        sebelum = (R[idx], v[idx])
        x, Rb, sb, vb, info = tabu_search(pop[idx], float(R[idx]), float(s[idx]), float(v[idx]), P, ev, rng, prm, frek, iter_maks)
        pop[idx], R[idx], s[idx], v[idx] = x, Rb, sb, vb
        ts_log["ts_n_eval"].append(ev.n_eval)
        ts_log["ts_R_sebelum"].append(float(sebelum[0])); ts_log["ts_R_sesudah"].append(Rb)
        ts_log["ts_viol_sebelum"].append(float(sebelum[1])); ts_log["ts_viol_sesudah"].append(vb)
        ts_log["ts_restart"].append(info["restart"])

    n_seed = config.n_semai(n) if prm["n_seed"] is None else int(prm["n_seed"])
    pop = init_population(P, rng, n, n_seed)
    R, s, v = ev.evaluate(pop)
    catat(pop, R, s, v)
    gen = 0
    while ev.n_eval + n <= budget:
        rank = deb_rank(R, v)
        elit = np.argsort(rank)[:E]
        par = pop[turnamen(rank, rng, n, prm["turnamen"])]
        p1, p2 = par[0::2], par[1::2]
        c1, c2 = sbx(p1, p2, prm["eta"], rng)
        pakai = (rng.random(len(p1)) < prm["p_sbx"])[:, None]
        kids = np.empty_like(pop)
        kids[0::2], kids[1::2] = np.where(pakai, c1, p1), np.where(pakai, c2, p2)
        mask = rng.random((n, N + 1)) < prm["laju_mut"] / N
        kids[:, N:] += mask * rng.normal(0.0, prm["sigma_mut"], (n, N + 1))
        mutasi_swap(kids, P, prm["p_swap"], rng)
        kids = np.clip(kids, 0.0, 1.0)
        Rk, sk, vk = ev.evaluate(kids)
        terburuk = deb_urut(Rk, vk)[::-1][:E]
        kids[terburuk], Rk[terburuk], sk[terburuk], vk[terburuk] = pop[elit], R[elit], s[elit], v[elit]
        pop, R, s, v = kids, Rk, sk, vk
        gen += 1
        if prm["ts_tiap"] > 0 and gen % int(prm["ts_tiap"]) == 0:
            for idx in np.argsort(deb_rank(R, v))[:int(prm["ts_elit"])]:     # TS memperbaiki elit
                if ev.n_eval < budget:
                    perbaiki(int(idx), int(prm["ts_iter"]))
        catat(pop, R, s, v)
    if ev.n_eval < budget:                                                    # sisa anggaran (< satu generasi): TS pada yang terbaik
        perbaiki(int(deb_urut(R, v)[0]), 10 ** 9)
        catat(pop, R, s, v)

    hasil = ev.hasil(seed, time.perf_counter() - t0)
    if trace:
        hasil.trace = {k: np.array(val) for k, val in rec.items()}
        hasil.trace.update({k: np.array(val) for k, val in ts_log.items()})
    return hasil
