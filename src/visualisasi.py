"""Grafik matplotlib untuk GUI (GA #0072B2, PSO #D55E00)."""
import matplotlib

import sys

if "ipykernel" not in sys.modules:          # di dalam notebook, jangan mengganti backend inline
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WARNA = {"GA": "#0072B2", "PSO": "#D55E00", "SA": "#CC79A7", "DE": "#009E73", "GATS": "#8C564B", "PSO-SA": "#E69F00", "DEVNS": "#56B4E9"}


def warna(metode):
    return WARNA.get(metode.split()[0], "#666666")


def _riwayat(runs):
    x = np.array([h[0] for h in runs[0].history])
    Y = np.array([[h[1] for h in r.history] for r in runs], float)
    return x, Y


def plot_konvergensi(hasil, R_opt=None):
    """Median R terbaik (garis) dan rentang kuartil (pita) terhadap jumlah evaluasi."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, runs in hasil.items():
        x, Y = _riwayat(runs)
        med, q1, q3 = (np.nanpercentile(Y, q, axis=0) for q in (50, 25, 75))
        ax.plot(x, med, color=warna(m), label=m)
        ax.fill_between(x, q1, q3, color=warna(m), alpha=0.2)
    if R_opt is not None:
        ax.axhline(R_opt, color="k", ls="--", lw=1, label="optimum sejati (brute force)")
    ax.set(xlabel="jumlah evaluasi", ylabel="R terbaik yang layak", title="Konvergensi")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    return fig


def plot_risiko_return(hasil, sigma_max):
    """Solusi akhir tiap seed pada bidang risiko-return."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, runs in hasil.items():
        ax.scatter([r.sigma for r in runs], [r.R for r in runs], color=warna(m), alpha=0.7, label=m)
    ax.axvline(sigma_max, color="k", ls="--", lw=1, label="batas risiko")
    ax.set(xlabel="risiko σ", ylabel="return ekspektasi R", title="Solusi akhir tiap seed")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    return fig


def plot_bobot(P, lots, judul=""):
    """Bar horizontal bobot tiap saham terpilih plus kas."""
    nilai = lots * P.harga_lot / P.D
    idx = np.where(lots > 0)[0]
    idx = idx[np.argsort(nilai[idx])]
    nama = [P.tickers[i] for i in idx] + ["KAS"]
    val = list(nilai[idx]) + [1.0 - nilai.sum()]
    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.4 * len(nama))))
    ax.barh(nama, val, color=["#E69F00"] * len(idx) + ["#999999"])
    for i, v in enumerate(val):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=8)
    ax.set(xlabel="bobot dari modal", title=judul or "Bobot portofolio")
    ax.set_xlim(0, max(val) * 1.15 + 0.02)
    fig.tight_layout()
    return fig


def plot_box(hasil, R_opt=None):
    """Sebaran R akhir antar seed (run tak layak dilewati)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    nama = list(hasil)
    data = [[r.R for r in hasil[m] if r.feasible] for m in nama]
    bp = ax.boxplot(data, tick_labels=nama, patch_artist=True)
    for patch, m in zip(bp["boxes"], nama):
        patch.set_facecolor(warna(m)); patch.set_alpha(0.5)
    if R_opt is not None:
        ax.axhline(R_opt, color="k", ls="--", lw=1)
    ax.set(ylabel="R akhir", title="Sebaran antar seed")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_konvergensi_profil(kurva, sigma_max):
    """Kurva konvergensi per profil risiko (satu panel tiap profil): median dan rentang kuartil tiap metode.

    kurva = {profil: {metode: hasil runner.konvergensi}}; sigma_max = {profil: batas risiko}.
    """
    profil = list(kurva)
    fig, axs = plt.subplots(1, len(profil), figsize=(5 * len(profil), 3.8), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, p in zip(axs, profil):
        for m, k in kurva[p].items():
            ax.plot(k["evaluasi"], k["median"], color=warna(m), label=m)
            ax.fill_between(k["evaluasi"], k["q1"], k["q3"], color=warna(m), alpha=0.2)
            if not np.isnan(k["capai_99"]):
                ax.axvline(k["capai_99"], color=warna(m), ls=":", lw=1)
        ax.set(title=f"{p} (σ_max = {sigma_max[p]:.3f})", xlabel="jumlah evaluasi")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("R terbaik yang layak")
    axs[0].legend(fontsize=8)
    fig.suptitle("Konvergensi menurut profil risiko (garis putus-putus: 99% perbaikan tercapai)", fontsize=10)
    fig.tight_layout()
    return fig


def plot_proses(trace, P, judul):
    """Proses satu run: sebaran populasi (risiko-return) pada awal, tengah, akhir, plus R terbaik per iterasi."""
    G = len(trace["R"])
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
    for ax, g in zip(axs[:3], [0, G // 2, G - 1]):
        lay = trace["viol"][g] <= 0
        ax.scatter(trace["sigma"][g][~lay], trace["R"][g][~lay], s=12, color="#999999", label="melanggar")
        ax.scatter(trace["sigma"][g][lay], trace["R"][g][lay], s=12, color="#2CA02C", label="layak")
        ax.axvline(P.sigma_max, color="k", ls="--", lw=1)
        ax.set(title=f"iterasi {g}", xlabel="σ", ylabel="R"); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    terbaik = np.array([np.nanmax(np.where(v <= 0, R, np.nan)) if (v <= 0).any() else np.nan
                        for R, v in zip(trace["R"], trace["viol"])])
    axs[3].plot(np.fmax.accumulate(np.nan_to_num(terbaik, nan=-np.inf)), color="#0072B2")
    axs[3].set(title="R terbaik s.d. iterasi ini", xlabel="iterasi"); axs[3].grid(alpha=0.3)
    fig.suptitle(judul)
    fig.tight_layout()
    return fig


def plot_proses_psosa(trace, P, judul, riwayat):
    """Proses satu run PSO-SA: R dan risiko solusi terbaik terhadap evaluasi, plus jumlah panggilan SA."""
    n = np.asarray(trace["n_eval"])
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
    ev_, R_ = np.array(riwayat, float).T          # riwayat Evaluator: memuat juga titik terbaik yang dilewati SA
    axs[0].plot(ev_, R_, color=WARNA["PSO-SA"])
    axs[0].set(title="R terbaik yang layak", xlabel="Evaluasi", ylabel="R")
    axs[1].plot(n, trace["gbest_sigma"], color=WARNA["PSO-SA"])
    axs[1].axhline(P.sigma_max, color="#999999", ls="--", label="batas σ_max")
    axs[1].set(title="Risiko solusi terbaik", xlabel="Evaluasi", ylabel="σ")
    axs[1].legend(fontsize=8)
    axs[2].step(n, trace["sa_calls"], where="post", color=WARNA["PSO-SA"])
    axs[2].set(title="Panggilan SA (kumulatif)", xlabel="Evaluasi")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(judul)
    fig.tight_layout()
    return fig


def plot_proses_sa(trace, P, judul):
    """Proses satu run SA: lintasan solusi saat ini (risiko-return), R saat ini, dan jadwal temperatur."""
    R = np.asarray(trace["R"]).ravel()
    sg = np.asarray(trace["sigma"]).ravel()
    T = np.asarray(trace["temperature"]).ravel()
    langkah = np.arange(len(R))
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.4))
    sc = axs[0].scatter(sg, R, c=langkah, cmap="viridis", s=4)
    axs[0].axvline(P.sigma_max, color="k", ls="--", lw=1)
    axs[0].set(title="lintasan solusi saat ini", xlabel="σ", ylabel="R"); axs[0].grid(alpha=0.3)
    fig.colorbar(sc, ax=axs[0], label="langkah")
    axs[1].plot(langkah, R, color=WARNA["SA"], lw=0.6)
    axs[1].set(title="R solusi saat ini", xlabel="langkah"); axs[1].grid(alpha=0.3)
    axs[2].semilogy(langkah, T, color="#444444")
    axs[2].set(title="jadwal temperatur", xlabel="langkah"); axs[2].grid(alpha=0.3)
    fig.suptitle(judul)
    fig.tight_layout()
    return fig


def plot_uji(nilai, D):
    """Nilai portofolio harian pada data uji."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for nama, v in nilai.items():
        if nama.split()[0] in WARNA:
            ax.plot(v, color=warna(nama), label=nama)
        else:
            ax.plot(v, color="#666666", ls="--" if "1/N" in nama else ":", label=nama)
    ax.axhline(D, color="k", lw=0.5)
    ax.set(xlabel="hari uji", ylabel="nilai portofolio (Rp)", title="Beli-dan-tahan pada data uji")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- penjelasan kromosom, operator GA, dan tabu list
def _label_tabu(kunci, tick):
    """Teks gerakan yang DILARANG (atribut di daftar tabu)."""
    if kunci[0] == "swap":
        return f"tukar: {tick[kunci[1]]} keluar, {tick[kunci[2]]} masuk"
    if kunci[0] == "bobot":
        return f"bobot: {tick[kunci[1]]} bertambah dari {tick[kunci[2]]}"
    return "kas naik" if kunci[1] > 0 else "kas turun"


def plot_pecah_kromosom(h, P, judul="Pemecahan satu kromosom menjadi portofolio"):
    """Enam panel: kunci -> bobot mentah -> bobot awal dan setelah cap -> lot -> bobot akhir -> rincian dana dan status kendala."""
    from matplotlib.patches import Patch
    N = P.n
    idx = np.arange(N)
    tick = list(P.tickers)
    fig, axs = plt.subplots(3, 2, figsize=(15, 11.5))
    pilih, kand = h["terpilih"], h["kandidat"]
    warna = np.where(pilih, "#E69F00", np.where(kand, "#9ecae1", "#d9d9d9"))

    ax = axs[0, 0]
    ax.bar(idx, h["kunci"], color=warna)
    ax.set_title(f"1. Kunci k_i: {int(pilih.sum())} kunci terbesar menentukan saham yang dibeli", fontsize=10)
    ax.set_ylabel("nilai gen [0,1]")
    ax.legend(handles=[Patch(color="#E69F00", label="terpilih (K terbesar)"), Patch(color="#9ecae1", label="terjangkau, tidak terpilih"),
                       Patch(color="#d9d9d9", label="tidak terjangkau (1 lot terlalu mahal)")], fontsize=7, loc="upper right", ncol=3)
    ax.set_ylim(0, 1.18)

    ax = axs[0, 1]
    ax.bar(idx, h["mentah"], color=np.where(pilih, "#E69F00", "#e6e6e6"))
    ax.set_title(f"2. Bobot mentah u_i;  g0 = {h['g0']:.3f}  =>  {100 * h['g0']:.1f}% modal sengaja jadi kas", fontsize=10)
    ax.set_ylabel("nilai gen [0,1]")

    ax = axs[1, 0]
    ax.bar(idx - 0.2, 100 * h["bobot_awal"], width=0.4, color="#9ecae1", label="bobot awal = (1 - g0) · u_i / Σ u")
    ax.bar(idx + 0.2, 100 * h["bobot_cap"], width=0.4, color="#E69F00", label="setelah batas cap")
    if P.cap < 1.0:
        ax.axhline(100 * P.cap, color="red", ls="--", lw=1, label=f"cap {P.cap:.0%}")
    ax.set_title("3. Normalisasi bobot dan pemotongan cap (kelebihan dibagi ke saham lain)", fontsize=10)
    ax.set_ylabel("% modal")
    ax.legend(fontsize=7)

    ax = axs[1, 1]
    ax.bar(idx, h["lot"], color=np.where(h["lot"] > 0, "#009E73", "#e6e6e6"))
    for i in np.where(h["lot"] > 0)[0]:
        ax.text(i, h["lot"][i], str(int(h["lot"][i])), ha="center", va="bottom", fontsize=8)
    ax.set(title="4. Lot bulat: n_i = ⌊ bobot · D / (harga lot · (1 + fee beli)) ⌋", ylabel="jumlah lot")
    ax.set_ylim(0, max(h["lot"].max() * 1.15, 1))

    ax = axs[2, 0]
    ax.bar(idx, 100 * h["bobot_akhir"], color=np.where(h["lot"] > 0, "#009E73", "#e6e6e6"))
    ax.set(title=f"5. Bobot akhir w_i setelah pembulatan lot;  kas akhir = {100 * h['kas']:.2f}% modal", ylabel="% modal")

    ax = axs[2, 1]
    r = h["rincian_dana"]
    bagian = [("Saham", r["saham"], "#009E73"), ("Fee beli", r["fee_beli"], "#D55E00"), ("Kas sengaja (g0)", r["kas_sengaja"], "#999999"),
              ("Kelebihan cap", r["kas_cap"], "#bbbbbb"), ("Sisa pembulatan lot", r["kas_pembulatan"], "#dddddd")]
    if r.get("kas_dilepas", 0.0) > 1e-6:
        bagian.append(("Dilepas oleh batas total biaya (C7b)", r["kas_dilepas"], "#f0c9a0"))
    kiri = 0.0
    for nama, nilai, c in bagian:
        ax.barh([0], [nilai / 1e6], left=kiri / 1e6, height=0.45, color=c, edgecolor="white", label=f"{nama}: Rp {nilai:,.0f}".replace(",", "."))
        kiri += nilai
    ax.set_xlim(0, P.D / 1e6)
    ax.set_ylim(-0.7, 2.5)
    ax.set(title=f"6. Rekonsiliasi modal Rp {P.D:,.0f} dan status kendala".replace(",", "."), xlabel="juta Rp", yticks=[])
    cek = "\n".join(("✓ " if v else "✗ ") + k for k, v in h["kendala"].items())
    ax.text(0.01, 0.97, cek + f"\nσ = {h['sigma']:.4f}  (batas {P.sigma_max:.4f})\nR bersih = {h['R']:.2%} per tahun", transform=ax.transAxes, ha="left", va="top",
            fontsize=9, bbox=dict(boxstyle="round", fc="#f0f7f0", ec="#009E73"))
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for a in (axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1], axs[2, 0]):
        a.set_xticks(idx, tick, rotation=90, fontsize=6)
        a.grid(axis="y", alpha=0.3)
    fig.suptitle(judul, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def plot_operator_ga(d, P, judul="Operator GA pada kromosom 2N+1"):
    """Empat kromosom sebagai pita warna (induk 1, induk 2, anak SBX, anak setelah mutasi) dan faktor sebaran β per gen."""
    N = P.n
    d_gen = len(d["induk1"])
    baris = np.stack([d["induk1"], d["induk2"], d["anak_sbx"], d["anak_mutasi"]])
    nama = ["Induk 1", "Induk 2", "Anak SBX", "Anak setelah mutasi"]
    kunci_h = ["induk1", "induk2", "anak_sbx", "anak_mutasi"]
    tick = list(P.tickers)
    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[4.3, 1.9], height_ratios=[3.3, 1.4], hspace=0.5, wspace=0.04)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(baris, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(4), nama)
    for x_ in (N - 0.5, 2 * N - 0.5):
        ax.axvline(x_, color="white", lw=2.5)
    for xc, teks in ((N / 2, "kunci k_1..k_N (menentukan saham)"), (N + N / 2, "bobot mentah u_1..u_N"), (2 * N, "g0")):
        ax.text(xc, -0.7, teks, ha="center", va="bottom", fontsize=9, fontweight="bold")
    handles = []
    if len(d["gen_dimutasi"]):
        handles.append(ax.scatter(d["gen_dimutasi"], [3] * len(d["gen_dimutasi"]), marker="*", s=190, color="#FFD700", edgecolor="black", zorder=5,
                                  label="gen termutasi (Gaussian)"))
    if d["tukar_kunci"] is not None:
        a, b = d["tukar_kunci"]
        handles.append(ax.scatter([a, b], [3, 3], marker="v", s=120, color="red", edgecolor="white", zorder=5,
                                  label=f"kunci ditukar: {tick[a]} (keluar) <-> {tick[b]} (masuk)"))
    ax.set_xlim(-0.5, d_gen - 0.5)
    ax.set_title(judul, pad=26)
    fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.14, fraction=0.06, aspect=45, label="nilai gen")

    at = fig.add_subplot(gs[0, 1])
    at.set_ylim(3.5, -0.5)
    at.axis("off")
    at.set_title("Saham terpilih (dekoder)", fontsize=10, pad=26)
    for k in range(4):
        himp = [tick[i] for i in sorted(d["himpunan"][kunci_h[k]])]
        teks = ", ".join(himp[:4]) + (",\n" + ", ".join(himp[4:8]) if len(himp) > 4 else "") + (",\n" + ", ".join(himp[8:]) if len(himp) > 8 else "")
        at.text(0.02, k, teks, va="center", fontsize=8.5)

    ax2 = fig.add_subplot(gs[1, 0])
    p1, p2, c = d["induk1"], d["induk2"], d["anak_sbx_mentah"][0]
    beda = np.abs(p1 - p2) > 1e-9
    beta = np.where(beda, (2 * c - p1 - p2) / np.where(beda, p1 - p2, 1.0), np.nan)
    ax2.plot(np.arange(d_gen), beta, ".-", color="#0072B2", lw=0.8)
    ax2.axhline(1.0, color="gray", ls="--", lw=1)
    ax2.set(title=f"Faktor sebaran SBX β per gen (η = {d['eta']:g}): β ≈ 1 anak dekat induk, β < 1 menyempit, β > 1 melebar", xlabel="indeks gen", ylabel="β")
    for x_ in (N - 0.5, 2 * N - 0.5):
        ax2.axvline(x_, color="black", lw=1)
    ax2.set_xlim(-0.5, d_gen - 0.5)
    ax2.grid(alpha=0.3)

    al = fig.add_subplot(gs[1, 1])
    al.axis("off")
    if handles:
        al.legend(handles=handles, loc="center left", fontsize=8.5, frameon=False)
    return fig


def plot_tabu(jejak, P, judul="Daftar tabu dan perjalanan Tabu Search"):
    """(A) siapa yang ada di daftar tabu tiap iterasi, (B) R sekarang vs R terbaik, (C) berapa tetangga yang diblokir."""
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    tick = list(P.tickers)
    it = [e for e in jejak if e["jenis"] == "iterasi"]
    rs = [e for e in jejak if e["jenis"] == "restart"]
    T = len(it)
    atribut = []
    for e in it:
        for a in e["tabu"]:
            if a not in atribut:
                atribut.append(a)
    kode = {"swap": 1, "bobot": 2, "kas": 3}
    M = np.zeros((max(len(atribut), 1), T))
    for t, e in enumerate(it):
        for a in e["tabu"]:
            M[atribut.index(a), t] = kode[a[0]]
    tinggi = max(2.5, 0.3 * len(atribut) + 1.2)
    fig = plt.figure(figsize=(14, tinggi + 6.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[tinggi, 2.6, 1.5], hspace=0.32, left=0.27, right=0.97, top=0.95, bottom=0.06)
    ax = fig.add_subplot(gs[0])
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["#f5f5f5", "#E69F00", "#56B4E9", "#CC79A7"]), vmin=0, vmax=3, interpolation="nearest",
              extent=(0.5, T + 0.5, len(atribut) - 0.5 if atribut else 0.5, -0.5))
    ax.set_yticks(range(len(atribut)), [_label_tabu(a, tick) for a in atribut], fontsize=7)
    for r, a in enumerate(atribut):
        masuk = [e["iterasi"] for e in it if e["tabu"] and e["tabu"][-1] == a]
        ax.scatter(masuk, [r] * len(masuk), marker="v", s=28, color="black", zorder=4)
    for e in rs:
        ax.axvline(e["iterasi"] + 0.5, color="red", ls="--", lw=1.4)
    ax.set_xlim(0.5, T + 0.5)
    ax.set(title=f"{judul}: gerakan yang sedang DILARANG (maksimum {max((len(e['tabu']) for e in it), default=0)} slot terisi)", xlabel="iterasi")
    ax.legend(handles=[Patch(color="#E69F00", label="tukar saham"), Patch(color="#56B4E9", label="pindah bobot"), Patch(color="#CC79A7", label="ubah kas"),
                       Line2D([], [], marker="v", color="black", ls="", label="saat gerakan dilarang masuk daftar"),
                       Line2D([], [], color="red", ls="--", label="restart: daftar dikosongkan")], fontsize=7, loc="lower left", ncol=1, framealpha=0.95)

    ax = fig.add_subplot(gs[1], sharex=ax)
    xs = [e["iterasi"] for e in it]
    ax.plot(xs, [100 * e["R"] for e in it], color="#999999", lw=1, marker=".", label="R solusi sekarang")
    ax.step(xs, [100 * e["R_terbaik"] for e in it], where="post", color="#0072B2", lw=2, label="R terbaik")
    asp = [e for e in it if e["aspirasi"]]
    if asp:
        ax.scatter([e["iterasi"] for e in asp], [100 * e["R"] for e in asp], marker="*", s=190, color="#FFD700", edgecolor="black", zorder=5,
                   label="aspirasi (gerakan tabu diizinkan karena mengalahkan R terbaik)")
    mng = [e for e in it if e["menang"]]
    ax.scatter([e["iterasi"] for e in mng], [100 * e["R_terbaik"] for e in mng], marker="o", s=22, color="#009E73", zorder=4, label="perbaikan R terbaik")
    for e in rs:
        ax.axvline(e["iterasi"] + 0.5, color="red", ls="--", lw=1.4)
    ax.set(ylabel="R bersih (%/tahun)", title="Perjalanan R: Tabu Search menerima gerakan yang lebih buruk agar bisa keluar dari optimum lokal")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2], sharex=ax)
    blok = [e["dilewati"] for e in it]
    ax.bar(xs, blok, color="#D55E00")
    if not any(blok):
        ax.text(0.5, 0.5, "tidak ada tetangga yang diblokir daftar tabu pada rangkaian iterasi ini", transform=ax.transAxes, ha="center", va="center", fontsize=9, color="#555555")
    ax.set(ylabel="tetangga lebih baik\nyang diblokir tabu", xlabel="iterasi", title="Seberapa sering daftar tabu benar-benar menolak tetangga terbaik")
    ax.set_yticks(range(0, max(blok + [1]) + 1))
    ax.grid(axis="y", alpha=0.3)
    return fig


def plot_mutasi_gaussian(d, P, judul="Mutasi Gaussian pada kromosom"):
    """(a) sebaran noise N(0, sigma^2) dan noise yang terpakai, (b) banyak gen yang termutasi per anak, (c) gen sebelum/sesudah, (d) bobot portofolio sebelum/sesudah."""
    N = P.n
    tick = list(P.tickers) + ["g0"]
    sig = d["sigma_mut"]
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.18)

    ax = fig.add_subplot(gs[0, 0])
    z = np.linspace(-4 * sig, 4 * sig, 400)
    dens = np.exp(-0.5 * (z / sig) ** 2) / (sig * np.sqrt(2 * np.pi))
    ax.plot(z, dens, color="#0072B2", lw=2)
    ax.fill_between(z, dens, where=np.abs(z) <= sig, color="#0072B2", alpha=0.25, label="±1σ (68%)")
    ax.fill_between(z, dens, where=(np.abs(z) > sig) & (np.abs(z) <= 2 * sig), color="#0072B2", alpha=0.12, label="±2σ (95%)")
    for e in d["eps"]:
        ax.axvline(e, color="#D55E00", lw=1.2, alpha=0.8)
    ax.scatter(d["eps"], np.exp(-0.5 * (d["eps"] / sig) ** 2) / (sig * np.sqrt(2 * np.pi)), color="#D55E00", zorder=5, s=36, label=f"noise yang terpakai ({len(d['eps'])} gen)")
    ax.set_title(f"(a) Noise ε ~ N(0, σ²) dengan σ = {sig:g}", fontsize=10)
    ax.set(xlabel="ε (geseran gen)", ylabel="kepadatan")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(0)
    jml = rng.binomial(N + 1, d["peluang_gen"], size=20000)
    nilai, cacah = np.unique(jml, return_counts=True)
    ax.bar(nilai, cacah / len(jml), color="#009E73", alpha=0.8)
    ax.axvline(d["jumlah_diharapkan"], color="red", ls="--", label=f"rata-rata = (N+1)·peluang = {d['jumlah_diharapkan']:.2f}")
    ax.set_title(f"(b) Gen termutasi per anak (peluang per gen = λ/N = {d['peluang_gen']:.3f})", fontsize=10)
    ax.set(xlabel="jumlah gen termutasi dari 43 gen bobot dan kas", ylabel="proporsi anak")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 0])
    idx = np.arange(N, 2 * N + 1)
    sb, ss = d["sebelum"][idx], d["sesudah"][idx]
    for g in d["gen"]:
        ax.axvspan(g - N - 0.5, g - N + 0.5, color="#fff2a8", zorder=0)
    ax.bar(idx - N - 0.2, sb, width=0.4, color="#9ecae1", label="sebelum mutasi")
    ax.bar(idx - N + 0.2, ss, width=0.4, color="#E69F00", label="sesudah mutasi")
    for g, e in zip(d["gen"], d["eps"]):
        j = g - N
        ax.annotate("", xy=(j + 0.2, ss[j]), xytext=(j - 0.2, sb[j]), arrowprops=dict(arrowstyle="->", color="red", lw=1.6))
        ax.text(j, max(sb[j], ss[j]) + 0.03, f"{e:+.2f}", ha="center", fontsize=8, color="red", fontweight="bold")
    ax.set_xticks(range(N + 1), tick, rotation=90, fontsize=6)
    ax.set_title("(c) Gen u_i dan g0 sebelum/sesudah mutasi (latar kuning = gen digeser)", fontsize=10)
    ax.set_ylabel("nilai gen [0,1]")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    hs, hp = d["keputusan"]["sebelum"], d["keputusan"]["sesudah"]
    pakai = np.where((hs["bobot_akhir"] > 0) | (hp["bobot_akhir"] > 0))[0]
    xs = np.arange(len(pakai))
    ax.bar(xs - 0.2, 100 * hs["bobot_akhir"][pakai], width=0.4, color="#9ecae1", label=f"sebelum: R = {hs['R']:.2%}, σ = {hs['sigma']:.4f} ({'layak' if hs['sigma'] <= P.sigma_max else 'MELANGGAR batas'})")
    ax.bar(xs + 0.2, 100 * hp["bobot_akhir"][pakai], width=0.4, color="#E69F00", label=f"sesudah: R = {hp['R']:.2%}, σ = {hp['sigma']:.4f} ({'layak' if hp['sigma'] <= P.sigma_max else 'MELANGGAR batas'}; batas {P.sigma_max:.4f})")
    ax.set_xticks(xs, [tick[i] for i in pakai], rotation=45, fontsize=8)
    himp_sama = set(np.where(hs["terpilih"])[0]) == set(np.where(hp["terpilih"])[0])
    ax.set_title(f"(d) Portofolio hasil dekode: saham terpilih {'sama' if himp_sama else 'berbeda'} (Gaussian hanya mengubah bobot)", fontsize=10)
    ax.set_ylabel("% modal")
    ax.set_ylim(0, 1.3 * max(hs["bobot_akhir"].max(), hp["bobot_akhir"].max()) * 100)
    ax.legend(fontsize=8, loc="upper center", ncol=1)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(judul + "  (kunci k_i tidak pernah dimutasi Gaussian; perubahan himpunan saham datang dari mutasi tukar kunci)", fontsize=12)
    return fig
