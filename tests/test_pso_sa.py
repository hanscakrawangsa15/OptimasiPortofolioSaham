
"""Tes hybrid PSO-SA: reproducibility, anggaran, trace, dan kendala."""

from dataclasses import replace

import numpy as np
import pytest

from algorithms import pso_sa
from data import buat_problem, muat_jendela
import config


def _P(K=7, nama="kasus_tetap"):
    """Membuat problem menggunakan data proyek ETS."""
    return buat_problem(muat_jendela(nama), K)


def test_pso_sa_reprodusibel():
    """Run dengan seed sama harus menghasilkan solusi yang sama."""
    P = _P(7)

    a = pso_sa.run(P, budget=500, seed=11)
    b = pso_sa.run(P, budget=500, seed=11)

    assert a.R == b.R
    assert a.sigma == b.sigma
    assert a.viol == b.viol
    assert np.array_equal(a.lots, b.lots)
    assert np.array_equal(a.x, b.x)


def test_pso_sa_anggaran_evaluasi():
    """Jumlah evaluasi tidak boleh melampaui anggaran."""
    P = _P(7)
    budget = 500

    hasil = pso_sa.run(P, budget=budget, seed=11)

    assert hasil.n_eval == budget
    assert hasil.n_eval <= budget


def test_pso_sa_hasil_memenuhi_batas_kardinalitas():
    """Jumlah saham yang dipilih tidak boleh melebihi K."""
    P = _P(7)

    hasil = pso_sa.run(P, budget=500, seed=11)

    assert (hasil.lots > 0).sum() <= P.K


def test_pso_sa_batas_modal():
    """Nilai pembelian saham tidak boleh melebihi modal."""
    P = _P(7)

    hasil = pso_sa.run(P, budget=500, seed=11)

    nilai_saham = (hasil.lots * P.harga_lot).sum()

    assert nilai_saham <= P.D + 1e-6


def test_pso_sa_trace_tidak_mengubah_hasil():
    """Mengaktifkan trace tidak boleh mengubah hasil optimasi."""
    P = _P(5)

    a = pso_sa.run(P, budget=500, seed=3)
    b = pso_sa.run(P, budget=500, seed=3, trace=True)

    assert a.R == b.R
    assert np.array_equal(a.lots, b.lots)
    assert np.array_equal(a.x, b.x)

    assert b.trace is not None
    assert len(b.trace["iteration"]) > 0
    assert b.trace["n_eval"][-1] == 500
    assert b.trace["sa_calls"][-1] > 0


def test_pso_sa_gbest_tidak_mundur():
    """Nilai gbest yang layak tidak boleh menurun."""
    P = _P(7)

    hasil = pso_sa.run(
        P,
        budget=2000,
        seed=11,
        trace=True,
    )

    R = hasil.trace["gbest_R"]
    viol = hasil.trace["gbest_viol"]

    # Periksa hanya solusi yang layak.
    R_layak = R[viol <= 0.0]

    if len(R_layak) > 1:
        assert (np.diff(R_layak) >= -1e-12).all()


def test_pso_sa_parameter_hybrid_dapat_diubah():
    """Parameter interval SA dan jumlah partikel yang diperbaiki dapat diubah."""
    P = _P(5)

    hasil = pso_sa.run(
        P,
        budget=500,
        seed=0,
        sa_interval=2,
        sa_top=1,
        sa_budget_per_particle=40,
    )

    assert hasil.n_eval == 500


def test_pso_sa_kendala_biaya_transaksi_c7a():
    """Modal harus mencukupi saham, biaya beli, dan estimasi biaya jual."""
    P_awal = _P(7)

    # Tarif yang sama dengan konfigurasi biaya GA-TS.
    P = replace(
        P_awal,
        biaya_beli=0.001933,
        biaya_jual=0.003933,
        anggaran_biaya_jual=True,
    )

    hasil = pso_sa.run(P, budget=500, seed=11)

    nilai_saham = hasil.lots * P.harga_lot

    biaya_beli = nilai_saham.sum() * P.biaya_beli

    estimasi_biaya_jual = (
        P.biaya_jual
        * (nilai_saham * (1.0 + P.mu)).sum()
    )

    total_kebutuhan_dana = (
        nilai_saham.sum()
        + biaya_beli
        + estimasi_biaya_jual
    )

    assert total_kebutuhan_dana <= P.D + 1e-6


def test_pso_sa_hasil_akhir_sesuai_evaluator():
    """Hasil akhir harus konsisten dengan evaluasi kromosom terbaik."""
    from decoder import decode
    from fitness import hitung

    P = _P(7)

    hasil = pso_sa.run(P, budget=500, seed=11)

    lots, w, kas = decode(hasil.x, P)

    R, sigma, viol = hitung(
        lots[np.newaxis, :],
        w[np.newaxis, :],
        np.array([kas]),
        P,
    )

    assert np.array_equal(lots, hasil.lots)
    assert float(R[0]) == pytest.approx(hasil.R)
    assert float(sigma[0]) == pytest.approx(hasil.sigma)
    assert float(viol[0]) == pytest.approx(hasil.viol)
