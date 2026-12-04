"""Dekoder kromosom 2N+1 -> lot bulat. Deterministik; hanya batas risiko yang bisa dilanggar.

Kendala opsional (default mati): batas sektor (sebelum pembulatan), biaya beli dan cadangan biaya jual C7a (dalam hitungan lot),
batas total biaya C7b dan bobot minimum semi-kontinu (setelah pembulatan). Ketiganya hanya menurunkan atau menggeser bobot, sehingga kendala lama tetap terjamin."""
import numpy as np

_EPS = 1e-12


def split(x, N):
    """Pisahkan kromosom menjadi (kunci, bobot mentah, gen kas)."""
    x = np.asarray(x, float)
    return x[..., :N], x[..., N:2 * N], x[..., 2 * N]


def _cap_redistribute(w, pilih, cap):
    # Potong bobot di atas cap, bagikan kelebihan ke saham terpilih yang belum penuh
    # (sebanding bobotnya), ulangi sampai stabil. Kelebihan yang tak bisa dibagi menjadi kas.
    w = w.copy()
    for _ in range(w.shape[1] + 1):
        lebih = w > cap + _EPS
        if not lebih.any():
            break
        excess = np.where(lebih, w - cap, 0.0).sum(1, keepdims=True)
        w = np.where(lebih, cap, w)
        bebas = pilih & (w < cap - _EPS)
        dasar = np.where(bebas, w, 0.0)
        ds = dasar.sum(1, keepdims=True)
        dasar = np.where(ds > 0, dasar, bebas.astype(float))   # semua bobot bebas nol -> sama rata
        ds = dasar.sum(1, keepdims=True)
        w = w + np.where(ds > 0, excess * dasar / np.where(ds > 0, ds, 1.0), 0.0)
    return np.minimum(w, cap)


def _cap_sektor(w, pilih, P):
    """Batas total bobot per sektor. Kelebihan sektor dibagi ke saham terpilih di sektor yang masih longgar
    (sebanding bobot, menghormati cap per saham). Langkah terakhir hanya MENURUNKAN bobot, sehingga batas
    sektor dan cap saham pasti terpenuhi; yang tak bisa dibagi menjadi kas."""
    S = np.zeros((P.n, len(P.nama_sektor)))
    S[np.arange(P.n), P.sektor] = 1.0
    cs = P.cap_sektor

    def skala_turun(w):
        jumlah = w @ S
        return w * (np.where(jumlah > cs + _EPS, cs / np.maximum(jumlah, _EPS), 1.0) @ S.T)

    for _ in range(2 * P.n):
        if not ((w @ S) > cs + _EPS).any():
            break
        w_baru = skala_turun(w)
        bebas = (((w_baru @ S) < cs - _EPS).astype(float) @ S.T) > 0
        layak = pilih & bebas
        if P.cap < 1.0:
            layak &= w_baru < P.cap - _EPS
        lepas = (w - w_baru).sum(1, keepdims=True)
        dasar = np.where(layak, w_baru, 0.0)
        ds = dasar.sum(1, keepdims=True)
        dasar = np.where(ds > 0, dasar, layak.astype(float))
        ds = dasar.sum(1, keepdims=True)
        w = w_baru + np.where(ds > 0, lepas * dasar / np.where(ds > 0, ds, 1.0), 0.0)
        if P.cap < 1.0:
            w = np.minimum(w, P.cap)
    return skala_turun(w)


def bobot_target(X, P):
    """Kromosom (M, 2N+1) -> (himpunan terpilih (M,N) bool, bobot target (M,N), g0 (M,))."""
    X = np.atleast_2d(np.asarray(X, float))
    M, N = X.shape[0], P.n
    if X.shape[1] != P.n_genes:
        raise ValueError(f"lebar kromosom {X.shape[1]} != n_genes {P.n_genes}")
    keys, raw, g0 = split(X, N)
    raw = np.clip(raw, 0.0, 1.0)
    g0 = np.clip(g0, 0.0, 1.0)

    layak = P.layak_beli                                       # saham terjangkau, lalu K kunci terbesar
    urut = np.argsort(-np.where(layak, keys, -np.inf), axis=1, kind="stable")[:, :P.K]
    pilih = np.zeros((M, N), bool)
    np.put_along_axis(pilih, urut, True, axis=1)
    pilih &= layak

    r = np.where(pilih, raw, 0.0)                              # (1 - g0) dibagi sebanding bobot mentah
    s = r.sum(1, keepdims=True)
    sama = pilih / np.maximum(pilih.sum(1, keepdims=True), 1)
    frac = np.where(s > 0, r / np.where(s > 0, s, 1.0), sama)
    w = (1.0 - g0)[:, None] * frac

    if P.cap < 1.0:
        w = _cap_redistribute(w, pilih, P.cap)
    if P.sektor is not None and P.cap_sektor < 1.0:
        w = _cap_sektor(w, pilih, P)
    return pilih, w, g0


def decode_batch(X, P):
    """Kromosom (M, 2N+1) -> (lots (M,N) int, bobot akhir (M,N), kas (M,))."""
    pilih, w, g0 = bobot_target(X, P)
    lots = np.floor(w * P.D / (P.harga_lot * P.faktor_dana)).astype(np.int64)   # biaya beli (dan biaya jual bila C7a) ikut dalam dana
    if P.batas_biaya is not None:                         # (C7b) total biaya transaksi <= batas_biaya x D: kecilkan semua lot berbanding lurus
        biaya = ((lots * P.harga_lot) * P.faktor_biaya).sum(1)
        skala = np.where(biaya > P.batas_biaya * P.D, P.batas_biaya * P.D / np.maximum(biaya, 1e-300), 1.0)
        lots = np.floor(lots * skala[:, None]).astype(np.int64)
    w_akhir = lots * P.harga_lot / P.D
    if P.w_min > 0.0:                                     # semi-kontinu: posisi di bawah w_min dilepas (jadi kas)
        buang = (lots > 0) & (w_akhir < P.w_min - _EPS)
        lots = np.where(buang, 0, lots)
        w_akhir = lots * P.harga_lot / P.D
    kas = np.maximum(1.0 - w_akhir.sum(1) * (1.0 + P.biaya_beli), 0.0)    # biaya beli hilang; sisa dana berbunga r_f
    return lots, w_akhir, kas


def decode(x, P):
    """Satu kromosom -> (lots (N,), bobot (N,), kas)."""
    lots, w, kas = decode_batch(np.asarray(x, float)[None, :], P)
    return lots[0], w[0], kas[0]


def init_population(P, rng, n, n_seed=0):
    """Populasi awal (n, 2N+1): acak seragam, g0 di [0; 0,5]; n_seed baris pertama disemai top-K."""
    N = P.n
    X = np.empty((n, P.n_genes))
    X[:, :N] = rng.random((n, N))
    X[:, N:2 * N] = rng.random((n, N))
    X[:, 2 * N] = rng.uniform(0.0, 0.5, n)
    skor = (P.mu - P.rf) / P.vol                               # heuristik: return lebih per unit risiko
    skor = (skor - skor.min()) / (skor.max() - skor.min() + 1e-12)
    for i in range(min(n_seed, n)):
        X[i, :N] = np.clip(skor + rng.normal(0.0, 0.05, N), 0.0, 1.0)
        X[i, N:2 * N] = rng.uniform(0.3, 1.0, N)
        X[i, 2 * N] = rng.uniform(0.0, 0.1)
    return X
