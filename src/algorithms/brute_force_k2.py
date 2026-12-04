"""Optimum sejati untuk K <= 2 dengan enumerasi penuh (acuan untuk menilai GA dan PSO)."""
import numpy as np


def brute_force_k2(P):
    # Optimum sejati untuk K <= 2: semua saham tunggal dan pasangan, semua kombinasi lot (n_i >= 1).
    # Mengembalikan dict {aturan_kas: (R, {saham: lot}, kas)}. Menghormati kendala opsional pada Problem.
    mu, cov, c, D, rf = P.mu, P.cov, P.harga_lot, P.D, P.rf
    N = P.n
    f = P.biaya_beli                                          # kendala opsional: biaya, C7a/C7b, bobot minimum, batas sektor
    kap, gb = P.faktor_dana, P.faktor_biaya                   # dana dan biaya per rupiah nilai saham (vektor per saham)
    beta = P.batas_biaya
    cs = P.cap_sektor if P.sektor is not None else 1.0
    terbaik = {"kas bebas": (-9.0, None, None), "kas <= 5%": (-9.0, None, None),
               "kas hanya dari pembulatan": (-9.0, None, None)}

    def catat(nama, R, lot, kas):
        if R > terbaik[nama][0]:
            terbaik[nama] = (float(R), lot, float(kas))

    def aturan(layak, kas, biaya_min):
        return {"kas bebas": layak, "kas <= 5%": layak & (kas <= 0.05),
                "kas hanya dari pembulatan": layak & (kas * D < biaya_min)}

    for i in range(N):
        n1 = np.arange(1, int(D // (c[i] * kap[i])) + 1)
        w1 = n1 * c[i] / D
        kas = 1 - w1 * (1 + f)
        sigma = w1 * np.sqrt(cov[i, i])
        R = w1 * mu[i] + kas * rf - P.biaya_jual * w1 * (1 + mu[i])
        ok1 = (sigma <= P.sigma_max) & (w1 >= P.w_min - 1e-12) & (w1 <= P.cap + 1e-12) & (w1 <= cs + 1e-12) & (kas >= 0) & (w1 * kap[i] <= 1 + 1e-12)
        if beta is not None:
            ok1 &= w1 * gb[i] <= beta + 1e-12
        for nama, m in aturan(ok1, kas, c[i]).items():
            if m.any():
                k = np.argmax(np.where(m, R, -9)); catat(nama, R[k], {P.tickers[i]: int(n1[k])}, kas[k])
        for j in range(i + 1, N):
            a = np.arange(1, int(D // (c[i] * kap[i])) + 1)[:, None]
            b = np.arange(1, int(D // (c[j] * kap[j])) + 1)[None, :]
            w1, w2 = a * c[i] / D, b * c[j] / D
            ok = w1 * kap[i] + w2 * kap[j] <= 1 + 1e-12
            if beta is not None:
                ok &= w1 * gb[i] + w2 * gb[j] <= beta + 1e-12
            ok &= (w1 >= P.w_min - 1e-12) & (w2 >= P.w_min - 1e-12) & (w1 <= P.cap + 1e-12) & (w2 <= P.cap + 1e-12)
            ok &= (w1 <= cs + 1e-12) & (w2 <= cs + 1e-12)
            if P.sektor is not None and P.sektor[i] == P.sektor[j]:
                ok &= (w1 + w2) <= cs + 1e-12
            kas = 1 - (w1 + w2) * (1 + f)
            var = w1 ** 2 * cov[i, i] + w2 ** 2 * cov[j, j] + 2 * w1 * w2 * cov[i, j]
            R = w1 * mu[i] + w2 * mu[j] + kas * rf - P.biaya_jual * (w1 * (1 + mu[i]) + w2 * (1 + mu[j]))
            layak = ok & (np.sqrt(var) <= P.sigma_max)
            for nama, m in aturan(layak, kas, c[i] + c[j]).items():
                if m.any():
                    idx = np.unravel_index(np.argmax(np.where(m, R, -9)), R.shape)
                    catat(nama, R[idx], {P.tickers[i]: int(a[idx[0], 0]), P.tickers[j]: int(b[0, idx[1]])}, kas[idx])
    return terbaik
