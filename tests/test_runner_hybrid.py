"""Pendaftaran hybrid di runner: varian awal PSO-SA tidak boleh diam-diam memakai parameter beku."""
import runner
from algorithms import pso_sa


def test_psosa_awal_dan_terpilih_mengirim_parameter_berbeda(monkeypatch):
    kiriman = []
    monkeypatch.setattr(pso_sa, "run", lambda P, **kw: kiriman.append(kw))
    for nama in ("PSO-SA", "PSO-SA terpilih"):
        runner.METODE[nama](None, 0, False)
    awal, terpilih = kiriman
    assert awal["w"] == pso_sa.PSOSA_AWAL["w"]
    assert terpilih["w"] == pso_sa.PSOSA_TERPILIH["w"] != awal["w"]


def test_nama_metode_semua_algoritma_terdaftar():
    for a in ("GA", "PSO", "SA", "DE", "GATS", "PSO-SA", "DEVNS"):
        for terpilih in (True, False):
            assert runner.nama_metode(a, terpilih) in runner.METODE
