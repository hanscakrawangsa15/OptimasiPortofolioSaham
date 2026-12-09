"""Tes GUI Streamlit dengan AppTest (tanpa browser)."""
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=120).run()


def test_awal_menampilkan_petunjuk():
    at = _app()
    assert not at.exception and any("Jalankan" in i.value for i in at.info)
    assert len(at.tabs) == 0


def test_jalankan_dua_algoritma():
    at = _app()
    at.sidebar.selectbox[1].select(2)                    # K = 2 -> ada acuan brute force
    at.sidebar.slider[0].set_value(3)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    assert len(at.tabs) == 13                            # 10 tab utama + 3 tab detail hybrid
    assert len(at.metric) >= 18                          # 6 metrik x 3 hybrid (default)
    assert any("Mann" in m.value for m in at.markdown)


def test_jalankan_sa():
    at = _app()
    at.sidebar.multiselect[0].set_value(["SA"])
    at.sidebar.slider[0].set_value(2)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    assert len(at.tabs) == 13 and len(at.metric) >= 5


def test_analisis_profil_risiko():
    at = _app()
    at.sidebar.selectbox[1].select(3)
    at.sidebar.multiselect[0].set_value(["GA", "PSO"])
    at.sidebar.slider[0].set_value(2)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    tombol = next(b for b in at.button if b.label == "Hitung analisis profil risiko")
    tombol.click()
    at.run()
    assert not at.exception
    teks = " ".join(m.value for m in at.markdown)
    assert "Pengaruh profil terhadap return akhir" in teks
    for profil in ("Konservatif", "Moderat", "Agresif"):
        assert profil in teks


def test_jalankan_de_dan_hasil_de_tampil():
    at = _app()
    at.sidebar.multiselect[0].set_value(["DE", "GA"])
    at.sidebar.slider[0].set_value(2)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    assert any("Differential Evolution" in h.value for h in at.subheader)


def test_jalankan_gats_dan_hasil_gats_tampil():
    at = _app()
    at.sidebar.multiselect[0].set_value(["GATS", "GA"])
    at.sidebar.selectbox[1].select(3)
    at.sidebar.slider[0].set_value(2)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    assert any("GATS" in c.value for c in at.caption) or any("GATS" in s_.value for s_ in at.subheader)
    assert any("Hasil GA-TS" in h.value for h in at.subheader)
    assert any("Tabu Search dipanggil" in c.value for c in at.caption)


def test_biaya_transaksi_aktif_dan_mempengaruhi_hasil():
    """Biaya selalu aktif, tampil di GUI, dan tarif yang lebih tinggi menurunkan return hasil optimasi."""
    def jalan(fb, fj):
        at = _app()
        at.sidebar.multiselect[0].set_value(["GA"])
        at.sidebar.selectbox[1].select(2)                # K = 2
        at.sidebar.slider[0].set_value(2)
        at.sidebar.number_input[1].set_value(fb)         # biaya beli (%)
        at.sidebar.number_input[2].set_value(fj)         # biaya jual (%)
        at.sidebar.number_input[3].set_value(5.0)        # beta maksimum agar C7b tidak menggigit
        at.sidebar.button[0].click()
        at.run()
        assert not at.exception
        biaya = [m for m in at.metric if m.label == "Biaya transaksi"]
        assert biaya and biaya[0].value.startswith("Rp")
        assert any("Biaya transaksi aktif" in c.value for c in at.caption)
        R = [m for m in at.metric if m.label.startswith("Return ekspektasi")][0].value
        return float(R.rstrip("%")), biaya[0].value

    R_murah, _ = jalan(0.01, 0.01)
    R_riil, biaya_riil = jalan(0.1933, 0.3933)
    R_mahal, _ = jalan(1.0, 2.0)
    assert R_murah > R_riil > R_mahal                    # biaya makin besar, return bersih makin kecil


@pytest.mark.parametrize("mode", [0, 1])                  # parameter terpilih dan awal
def test_tiga_hybrid_dan_sa_tampil_dengan_grafik_proses(mode):
    at = _app()
    at.sidebar.multiselect[0].set_value(["PSO-SA", "DEVNS", "SA"])
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[mode])
    at.sidebar.slider[0].set_value(1)
    at.sidebar.button[0].click()
    at.run()
    assert not at.exception
    teks = " ".join(c.value for c in at.caption)
    assert "VNS dipanggil" in teks and "Simulated Annealing dipanggil" in teks
    judul = [h.value for h in at.subheader]
    for bagian in ("Perbandingan GA-TS, PSO-SA, dan DE-VNS", "Hasil GA-TS", "Hasil PSO-SA", "Hasil DE-VNS"):
        assert any(bagian in j for j in judul), bagian
