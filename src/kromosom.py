"""Pemecahan kromosom 2N+1 langkah demi langkah dan demonstrasi operator GA (untuk penjelasan dan visualisasi).

`pecah_kromosom` mengulang dekoder satu langkah demi satu langkah dan mengembalikan semua nilai antara; hasil akhirnya
selalu identik dengan `decoder.decode_batch` (dijaga tes). `demo_operator_ga` memperlihatkan SBX, mutasi Gaussian, dan
mutasi tukar kunci pada dua induk.
"""
import numpy as np

from algorithms.ga import sbx
from decoder import _cap_redistribute, bobot_target, decode_batch, split


def pecah_kromosom(x, P):
    """Langkah-langkah dekoder untuk satu kromosom x. Mengembalikan dict nilai antara, rincian dana, dan status kendala."""
    x = np.asarray(x, float)
    N = P.n
    kunci, mentah, g0 = split(x, N)
    mentah = np.clip(mentah, 0.0, 1.0)
    g0 = float(np.clip(g0, 0.0, 1.0))
    kandidat = P.layak_beli.copy()
    pilih, w_target, _ = bobot_target(x[None, :], P)
    terpilih, w_t = pilih[0], w_target[0]

    r = np.where(terpilih, mentah, 0.0)
    jumlah = r.sum()
    rasio = r / jumlah if jumlah > 0 else terpilih / max(int(terpilih.sum()), 1)
    bobot_awal = (1.0 - g0) * rasio
    if P.sektor is not None and P.cap_sektor < 1.0:
        bobot_cap = w_t.copy()                                       # batas sektor ikut menentukan bobot target
    elif P.cap < 1.0:
        bobot_cap = _cap_redistribute(bobot_awal[None, :], terpilih[None, :], P.cap)[0]
    else:
        bobot_cap = bobot_awal.copy()

    lots, w_akhir, kas = decode_batch(x[None, :], P)
    lot, bobot_akhir, kas = lots[0], w_akhir[0], float(kas[0])
    biaya = lot * P.harga_lot
    saham = float(biaya.sum())
    fee = saham * P.biaya_beli
    lot0 = np.floor(w_t * P.D / (P.harga_lot * P.faktor_dana)).astype(np.int64)         # lot sebelum batas biaya C7b dan bobot minimum
    saham0 = float((lot0 * P.harga_lot).sum())
    rincian = dict(saham=saham, fee_beli=fee, kas_sengaja=g0 * P.D, kas_cap=max(0.0, P.D * (1.0 - g0 - float(w_t.sum()))),
                   kas_pembulatan=P.D * float(w_t.sum()) - saham0 * (1.0 + P.biaya_beli),
                   kas_dilepas=(saham0 - saham) * (1.0 + P.biaya_beli))
    biaya_jual = float(P.biaya_jual * (biaya * (1.0 + P.mu)).sum())
    rincian_biaya = dict(beli=fee, jual_perkiraan=biaya_jual, total=fee + biaya_jual, kas_setelah_beli=P.D - saham - fee)
    sigma = float(np.sqrt(bobot_akhir @ P.cov @ bobot_akhir))
    R = float(bobot_akhir @ P.mu + kas * P.rf - P.biaya_jual * (bobot_akhir * (1.0 + P.mu)).sum())
    kendala = {"lot bulat >= 0": bool((lot >= 0).all()), "saham <= K": bool((lot > 0).sum() <= P.K),
               "bobot <= cap": bool((bobot_akhir <= P.cap + 1e-9).all()), "dana + biaya <= modal": bool(saham * (1.0 + P.biaya_beli) <= P.D + 1e-6),
               "kas >= 0": bool(kas >= -1e-12), "risiko sigma <= sigma_max": bool(sigma <= P.sigma_max)}
    if P.anggaran_biaya_jual:
        kendala["modal >= saham + biaya beli + biaya jual (C7a)"] = bool(saham + fee + biaya_jual <= P.D + 1e-6)
    if P.batas_biaya is not None:
        kendala["total biaya <= batas (C7b)"] = bool(fee + biaya_jual <= P.batas_biaya * P.D + 1e-6)
    return dict(kunci=kunci, mentah=mentah, g0=g0, kandidat=kandidat, terpilih=terpilih, rasio=rasio, bobot_awal=bobot_awal,
                bobot_cap=bobot_cap, lot=lot, bobot_akhir=bobot_akhir, kas=kas, rincian_dana=rincian, biaya=rincian_biaya, sigma=sigma, R=R,
                kendala=kendala)


def demo_operator_ga(p1, p2, P, rng, eta=15.0, sigma_mut=0.1, laju_mut=1.0, p_swap=1.0):
    """SBX -> mutasi Gaussian -> mutasi tukar kunci pada dua induk, dengan catatan gen yang berubah."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    N = P.n
    c1, c2 = sbx(p1[None, :], p2[None, :], eta, rng)
    mentah = np.stack([c1[0], c2[0]])
    anak = np.clip(mentah[0], 0.0, 1.0)
    sbx_clip = anak.copy()
    mask = rng.random(N + 1) < laju_mut / N                              # mutasi Gaussian: bobot mentah dan g0
    gen_dimutasi = N + np.where(mask)[0]
    anak[gen_dimutasi] += rng.normal(0.0, sigma_mut, len(gen_dimutasi))
    tukar = None
    kand = np.where(P.layak_beli)[0]
    if len(kand) > P.K and rng.random() < p_swap:                        # mutasi tukar: satu kunci terpilih <-> satu tak terpilih
        urut = kand[np.argsort(-anak[kand], kind="stable")]
        a, b = int(urut[rng.integers(0, P.K)]), int(urut[rng.integers(P.K, len(urut))])
        anak[a], anak[b] = anak[b], anak[a]
        tukar = (a, b)
    anak = np.clip(anak, 0.0, 1.0)

    def himpunan(x):
        return np.where(bobot_target(np.asarray(x)[None, :], P)[0][0])[0]

    return dict(induk1=p1, induk2=p2, anak_sbx_mentah=mentah, anak_sbx=sbx_clip, anak_mutasi=anak, gen_dimutasi=gen_dimutasi,
                tukar_kunci=tukar, eta=eta,
                himpunan=dict(induk1=himpunan(p1), induk2=himpunan(p2), anak_sbx=himpunan(sbx_clip), anak_mutasi=himpunan(anak)))


def demo_mutasi_gaussian(x, P, rng, sigma_mut=0.1, laju_mut=1.0, minimal=0):
    """Mutasi Gaussian satu kromosom: tiap gen bobot mentah dan gen kas bermutasi dengan peluang laju_mut/N, x_j += N(0, sigma_mut^2).

    minimal > 0 memaksa sedikitnya sekian gen termutasi (hanya untuk demonstrasi agar efeknya terlihat)."""
    x = np.asarray(x, float)
    N = P.n
    mask = rng.random(N + 1) < laju_mut / N
    gen = N + np.where(mask)[0]
    if minimal and len(gen) < minimal:
        sisa = np.setdiff1d(np.arange(N, 2 * N + 1), gen)
        gen = np.concatenate([gen, rng.choice(sisa, minimal - len(gen), replace=False)])
    gen = np.sort(gen)
    eps = rng.normal(0.0, sigma_mut, len(gen))
    y = x.copy()
    y[gen] = y[gen] + eps
    mentah = y.copy()
    y = np.clip(y, 0.0, 1.0)
    return dict(sebelum=x, sesudah=y, sesudah_mentah=mentah, gen=gen, eps=eps, sigma_mut=sigma_mut, laju_mut=laju_mut,
                peluang_gen=laju_mut / N, jumlah_diharapkan=laju_mut * (N + 1) / N,
                terpotong=(mentah[gen] < 0.0) | (mentah[gen] > 1.0),
                keputusan=dict(sebelum=pecah_kromosom(x, P), sesudah=pecah_kromosom(y, P)))
