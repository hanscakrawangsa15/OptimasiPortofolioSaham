"""Isi tab "Hybrid": hasil tersimpan GA-TS, PSO-SA, dan DE-VNS dari notebook (tidak menjalankan ulang eksperimen)."""
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
import visualisasi as viz

CSV = os.path.join(config.HASIL_DIR, "csv")
GAMBAR = os.path.join(config.HASIL_DIR, "gambar")
NAMA = {"GATS": "GA-TS", "DEVNS": "DE-VNS"}


def _csv(nama):
    berkas = os.path.join(CSV, nama)
    return pd.read_csv(berkas) if os.path.exists(berkas) else None


def _json(nama):
    berkas = os.path.join(CSV, nama)
    if not os.path.exists(berkas):
        return None
    with open(berkas, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _gabungan(berkas):
    """Gabungkan hasil kasus tetap dari tiga sumber. Hybrid masing-masing sumber, DE (pembanding) dari Fase 2."""
    potongan = []
    for nama, pilih in zip(berkas, (["GATS"], ["DEVNS"], ["PSO-SA", "DE"])):
        d = _csv(nama)
        if d is None:
            continue
        if "data" in d:
            d = d[d["data"] == "kasus_tetap"]
        potongan.append(d[d["algoritma"].isin(pilih)])
    if not potongan:
        return None
    d = pd.concat(potongan, ignore_index=True)
    d["algoritma"] = d["algoritma"].replace(NAMA)
    return d


def _gambar(daftar):
    for nama, keterangan in daftar:
        berkas = os.path.join(GAMBAR, nama)
        if os.path.exists(berkas):
            st.image(berkas, caption=keterangan)


def _parameter(prm):
    return ", ".join(f"{k} = {v}" for k, v in prm.items() if v is not None)


def _perbandingan():
    st.subheader("Perbandingan GA-TS, PSO-SA, dan DE-VNS (kasus tetap)")
    st.caption("Sumber: hasil tersimpan tiap notebook. Sama untuk semuanya: modal Rp 5 juta, σ_max 1,5×, 30 seed, "
               "20.000 evaluasi, biaya beli 0,1933% dan jual 0,3933% dengan C7a (GA-TS juga C7b 1%, yang tidak memotong lot "
               "pada tarif ini). DE ikut sebagai pembanding. "
               "Tidak mengikuti pengaturan di sisi kiri.")
    hasil = _gabungan(("gats_kasus_tetap.csv", "devns_kasus_tetap.csv", "fase2_hasil.csv"))
    if hasil is None:
        st.info("Berkas hasil belum ada di hasil/csv/.")
        return
    med = (100 * hasil.groupby(["K", "algoritma"])["R"].median()).unstack("algoritma")
    st.markdown("**Median R bersih per K (%/tahun)**; nilai tertinggi tiap baris ditebalkan")
    st.dataframe(med.style.format("{:.3f}").highlight_max(axis=1, props="font-weight: bold"))
    riwayat = _gabungan(("gats_konvergensi.csv", "devns_konvergensi.csv", "fase2_riwayat.csv"))
    if riwayat is None:
        return
    pilihan = sorted(int(k) for k in riwayat["K"].unique())
    K = st.selectbox("K untuk kurva konvergensi", pilihan, index=len(pilihan) - 1, key="hybrid_k")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    garis = {"GA-TS": "-", "PSO-SA": "--", "DE-VNS": "-.", "DE": ":"}
    kunci = {"GA-TS": "GATS", "DE-VNS": "DEVNS"}
    for a, g in riwayat[riwayat["K"] == K].groupby("algoritma"):
        kurva = 100 * g.groupby("n_eval")["R"].median()
        ax.plot(kurva.index, kurva.values, ls=garis.get(a, "-"), color=viz.warna(kunci.get(a, a)), label=a)
    ax.set(xlabel="Evaluasi", ylabel="Median R terbaik (%/tahun)", title=f"Konvergensi, K = {K}")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def _gats():
    st.subheader("Hasil GA-TS (notebook GATS, dengan biaya transaksi riil)")
    st.caption("Kendala biaya pada notebook ini: C7a dan C7b (total biaya ≤ 1% modal).")
    beku = _json("gats_parameter_beku.json")
    if beku:
        st.write(f"Parameter beku (penalaan {beku['data_penalaan']}, K = {beku['K']}): {_parameter(beku['parameter'])}")
    abl = _csv("gats_ablasi.csv")
    if abl is not None:
        st.markdown("**Ablasi: kontribusi tiap komponen (median R, %)**")
        st.dataframe((100 * abl.groupby(["K", "varian"])["R"].median()).unstack("K").style.format("{:.3f}"))
    c7 = _csv("gats_kendala_biaya_total.csv")
    if c7 is not None:
        t = c7.groupby(["K", "skenario"]).agg(R=("R", "median"), total=("total", "median")).reset_index()
        t["R"] *= 100
        t["total"] *= 100 / config.D_UTAMA
        t.columns = ["K", "Pengaturan", "Median R bersih (%)", "Total biaya (% modal)"]
        st.markdown("**Kendala total biaya transaksi (C7)**")
        st.dataframe(t.style.format({"Median R bersih (%)": "{:.3f}", "Total biaya (% modal)": "{:.3f}"}), hide_index=True)
    _gambar((("gats_pecah_kromosom_k2.png", "Pemecahan kromosom, K = 2"),
             ("gats_pecah_kromosom_k10_cap.png", "Pemecahan kromosom, K = 10 dengan batas 20%"),
             ("gats_operator_ga.png", "Operator GA: crossover dan mutasi"),
             ("gats_mutasi_gaussian.png", "Mutasi Gaussian"),
             ("gats_daftar_tabu.png", "Daftar tabu selama pencarian")))


def _psosa():
    st.subheader("Hasil PSO-SA (notebook PSOSA)")
    st.caption("Kendala biaya: C7a aktif, C7b tidak aktif (sama dengan eksperimen Fase 2).")
    beku = (_json("fase1_parameter_beku.json") or {}).get("PSO-SA")
    if beku:
        st.write(f"Parameter beku (kandidat {beku['kandidat']}, {beku['problem_tuning']}): {_parameter(beku['parameter'])}")
    ringkas = _csv("fase1_psosa_ringkasan.csv")
    if ringkas is not None:
        st.markdown("**Penalaan: empat kandidat konfigurasi**")
        st.dataframe(ringkas.style.format({"Success_Rate": "{:.0%}", "Median_Return_Layak": "{:.4f}", "Mean_Return_Layak": "{:.4f}",
                                           "Std_Return_Layak": "{:.4f}", "Median_Volatilitas": "{:.4f}", "Median_Waktu": "{:.2f}"}),
                     hide_index=True)
    uji = _csv("fase1_psosa_wilcoxon.csv")
    if uji is not None:
        st.markdown("**Wilcoxon berpasangan: kandidat terpilih melawan kandidat lain**")
        st.dataframe(uji, hide_index=True)
        if not uji["Signifikan_0.05"].any():
            st.write("Tidak ada selisih antar kandidat yang signifikan pada α = 0,05.")


def _devns():
    st.subheader("Hasil DE-VNS (notebook DEVNS)")
    st.caption("Kendala biaya: C7a aktif, C7b hanya pada eksperimen C7b.")
    beku = (_json("devns_parameter_beku.json") or {}).get("DEVNS")
    if beku:
        st.write(f"Parameter beku: {_parameter(beku['parameter'])}")
    uji = _csv("devns_statistik.csv")
    if uji is not None:
        n_sig = int((uji["p_holm"] < 0.05).sum())
        st.markdown("**DE-VNS melawan DE per masalah** (menang, seri, kalah antar seed; Wilcoxon, koreksi Holm)")
        st.write(f"{n_sig} dari {len(uji)} masalah berbeda nyata setelah koreksi Holm.")
        st.dataframe(uji.style.format({"median_delta": "{:+.5f}", "p": "{:.4f}", "p_holm": "{:.4f}"}), hide_index=True)
    _gambar((("devns_penalaan.png", "Penalaan parameter VNS"),
             ("devns_kasus_tetap.png", "Kasus tetap: sebaran R"),
             ("devns_konvergensi.png", "Konvergensi"),
             ("devns_trace_vns.png", "Kontribusi neighborhood VNS"),
             ("devns_ablasi.png", "Ablasi"),
             ("devns_risk_return.png", "Risiko dan return"),
             ("devns_alokasi_dan_uji.png", "Alokasi dan kinerja data uji"),
             ("devns_walkforward.png", "Walk-forward lima jendela"),
             ("devns_biaya.png", "Sensitivitas biaya dan kendala C7")))


def tampilkan():
    _perbandingan()
    st.divider()
    t_gats, t_psosa, t_devns = st.tabs(["Detail GA-TS", "Detail PSO-SA", "Detail DE-VNS"])
    with t_gats:
        _gats()
    with t_psosa:
        _psosa()
    with t_devns:
        _devns()
