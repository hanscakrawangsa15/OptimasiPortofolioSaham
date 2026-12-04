"""Konfigurasi proyek optimasi portofolio LQ45 (batas risiko, kardinalitas, lot)."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
HASIL_DIR = os.path.join(ROOT, "hasil")

# Kandidat konstituen LQ45. Ticker tanpa data cukup dibuang otomatis saat
# pengunduhan. Cocokkan dengan daftar resmi IDX periode yang kamu pakai.
TICKERS = [
    "ACES", "ADRO", "AKRA", "AMMN", "AMRT", "ANTM", "ARTO", "ASII", "BBCA",
    "BBNI", "BBRI", "BBTN", "BMRI", "BRIS", "BRPT", "BUKA", "CPIN", "ESSA",
    "EXCL", "GGRM", "GOTO", "HRUM", "ICBP", "INCO", "INDF", "INKP", "INTP",
    "ISAT", "ITMG", "JPFA", "KLBF", "MAPI", "MBMA", "MDKA", "MEDC", "MTEL",
    "PGAS", "PGEO", "PTBA", "SIDO", "SMGR", "SMRA", "TLKM", "TOWR", "UNTR",
    "UNVR",
]
TICKERS = [t + ".JK" for t in TICKERS]

START = "2021-10-01"
END = "2026-10-01"
TRAIN_END = "2025-09-30"   # kasus tetap (perbandingan algoritma): latih s.d. tanggal ini
TRADING_DAYS = 252
MAX_MISSING = 0.05         # ticker dengan data kosong > 5% (Adj Close) dibuang

RISK_FREE = 0.05           # per tahun

# ---- Masalah optimasi: maksimasi return ekspektasi di bawah batas risiko ----
K_LIST = [2, 3, 5, 7, 10]                # jumlah saham maksimum
SIGMA_MULT = [1.5, 2.0, 2.5]             # batas risiko = kelipatan vol portofolio 1/N
D_LEVELS = [5e6, 10e6, 20e6, 35e6, 50e6, 100e6]   # modal (Rp)
D_UTAMA = 5e6                            # modal utama (Rp)
LOT_SIZE = 100                           # 1 lot = 100 lembar; harga beli = harga RAW
MAX_WEIGHT = 0.20                        # batas per saham ...
CAP_BERLAKU_MULAI_K = 7                  # ... hanya berlaku untuk K >= 7

# ---- Walk-forward (hari bursa) ----
WINDOW_TRAIN = 504
WINDOW_TEST = 126
WINDOW_STEP = 126

BUDGET_EVAL = 20_000                     # anggaran evaluasi per run (semua metaheuristik)
HISTORY_STEP = 200                       # riwayat konvergensi dicatat tiap 200 evaluasi
N_JENDELA = 5


# ---- Konsistensi antar metaheuristik (spesifikasi bagian 5-6) ----
SEED_FRAKSI = 0.10                       # proporsi populasi awal yang disemai top-K dengan g0 rendah (semua algoritma)


def n_semai(ukuran_populasi):
    """Jumlah individu awal yang disemai: sama proporsinya untuk GA, PSO, DE; SA (satu individu) selalu disemai."""
    return max(1, round(SEED_FRAKSI * ukuran_populasi))


# ---- Fase 1: penalaan parameter (hanya data latih jendela 1, K = 7, 1,5x; 30 run per titik grid) ----
TUNING_DATA = "jendela_1"
TUNING_K = 7
TUNING_MULT = 1.5
TUNING_SEEDS = tuple(range(100, 130))    # terpisah dari seed evaluasi akhir (0..29)
TUNING_TOLERANSI = 0.001                 # selisih median <= ini dianggap seri; menang yang simpangan bakunya terkecil
SEEDS_FASE2 = tuple(range(30))           # seed sama untuk semua algoritma pada Fase 2


# ---- Kendala opsional (default MATI; hasil Fase 1/2 dihitung tanpa ini) ----
W_MIN = 0.0                              # bobot minimum saham yang dipegang (semi-kontinu); 0 = mati
CAP_SEKTOR = 1.0                         # batas total bobot per sektor; 1.0 = mati
BIAYA_BELI = 0.0                         # biaya beli sebagai pecahan nilai transaksi (asumsi, bergantung broker)
BIAYA_JUAL = 0.0                         # biaya jual (+ pajak) pada akhir periode uji
SEKTOR_CSV = "sektor.csv"                # data/sektor.csv (sektor Yahoo Finance, bukan IDX-IC)
ANGGARAN_BIAYA_JUAL = False              # (C7a) modal harus cukup menutup biaya beli DAN biaya jual perkiraan; False = mati
# Tarif riil BEI (pecahan nilai transaksi), dipakai GUI dan notebook GA-TS:
#   beli = komisi 0,15% + levy BEI 0,03% x (1+PPN 11%) + KPEI 0,01%
#   jual = komisi 0,25% + levy/KPEI yang sama + PPh final 0,1%
TARIF_BELI_RIIL = 0.0015 + 0.0003 * 1.11 + 0.0001
TARIF_JUAL_RIIL = 0.0025 + 0.0003 * 1.11 + 0.0001 + 0.001
BATAS_BIAYA_WAJIB = 0.01                 # (C7b) nilai wajib GUI dan notebook GA-TS: total biaya <= 1% modal (tidak menggigit pada tarif riil)
BATAS_BIAYA = None                       # (C7b) total biaya transaksi <= BATAS_BIAYA x modal (mis. 0,005 = 0,5%); None = mati
