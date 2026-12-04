# Kendala tambahan: perbandingan dan alasan

Kendala baru bersifat **opsional dan default-nya mati**, sehingga Fase 1, Fase 2, dan Bab 3–4 laporan tidak berubah
(dicek tes `test_default_mereproduksi_fase2_bit_per_bit` pada 17 run sampel dari semua algoritma: lot dan R identik dengan `fase2_hasil.csv`).
Menyalakannya lewat argumen `buat_problem(..., w_min=, cap_sektor=, biaya_beli=, biaya_jual=)` atau `config.py`.
Data sektor: `data/sektor.csv` (sektor Yahoo Finance, bukan IDX-IC; lihat `data/sektor_catatan.md`).

## 1. Kendala yang sudah ada

| Kendala | Cara ditegakkan | Alasan |
|---|---|---|
| Dana ≤ modal, kas ≥ 0 | Dekoder (pembulatan lot ke bawah) | Tidak bisa membeli lebih dari uang yang ada |
| Lot bulat (100 lembar) | Dekoder | Aturan perdagangan BEI |
| Paling banyak K saham | Dekoder (K kunci terbesar) | Batas kompleksitas dan biaya pengelolaan |
| Bobot ≤ 20% per saham (K ≥ 7) | Dekoder (potong dan bagi ulang) | Mencegah satu saham mendominasi |
| Tanpa short selling, leverage | Dekoder | Investor ritel |
| Risiko σ ≤ σ_max | Aturan Deb (`viol`) | Satu-satunya kendala yang bisa dilanggar |
| Kas ≤ 5% | Hanya dilaporkan (lunak) | Tidak dipaksakan |

## 2. Kendala yang ditambahkan

| Kendala | Definisi | Cara ditegakkan | Mengapa dibutuhkan |
|---|---|---|---|
| **Bobot minimum** (`w_min`) | Saham yang dipegang harus ≥ w_min dari modal; yang di bawahnya dilepas jadi kas (semi-kontinu) | Dekoder, setelah pembulatan lot | Menghilangkan posisi "remah": saham yang hanya menambal sisa pembulatan (mis. AKRA 1,5% pada K=10) tidak bermakna dan tetap menanggung biaya transaksi |
| **Batas sektor** (`cap_sektor`) | Total bobot satu sektor ≤ cap | Dekoder, sebelum pembulatan (kelebihan dibagi ke sektor lain, sisanya kas) | Portofolio dasar menumpuk di satu sektor: pada kasus tetap K=7 modal Rp 5 juta, Energi 48,2% (ADRO, AKRA, MEDC) dan Bahan Dasar 26,2%. Risiko konsentrasi sektor tidak tertangkap oleh batas 20% per saham maupun σ_max |
| **Biaya transaksi** (`biaya_beli`, `biaya_jual`) | Biaya beli ikut dalam dana; biaya jual dipotong di akhir periode uji | Dekoder, `R`, dan `nilai_uji` | Return ekspektasi dasar terlalu optimistis. Pada modal kecil, biaya tetap nyata dan ikut menentukan apakah posisi kecil layak dibeli |

Nilai 5%, 40%, 0,15%, dan 0,25% adalah asumsi demonstrasi, bukan fakta: tarif komisi bergantung pada broker. Biaya jual dipotong pada hari terakhir uji, sehingga volatilitas dan drawdown uji memuat satu penurunan harian buatan; kecil, tetapi tidak nol.

**Pembaruan:** sejak notebook GA-TS (`notebooks/GATS_Portofolio_LQ45.ipynb`), biaya jual juga masuk **fungsi tujuan** lewat nilai jual perkiraan `w(1+mu)` (saat `biaya_jual > 0`). Tabel demo di bawah dihitung SEBELUM perubahan itu (biaya jual hanya di penilaian uji); jalankan ulang `python3 src/kendala.py` untuk angka yang sesuai. Default (biaya = 0) tidak berubah.

## 3. Hasil demo (kasus tetap, 4 algoritma × 10 seed, parameter beku Fase 1)

Sumber: `hasil/csv/kendala_tambahan_run.csv`, `kendala_tambahan_ringkasan.csv`, `kendala_tambahan_k2.csv`
(dibuat `python3 src/kendala.py`). Semua 800 run layak (σ ≤ σ_max). Angka = median antar run dan algoritma.
Parameter algoritma ditala **tanpa** kendala ini, jadi hasilnya indikatif, bukan hasil Fase 2 yang baru.

| K | Modal | Skenario | Saham | Sektor terbesar (%) | R (%) | Return uji (%/thn) |
|---|---|---|---|---|---|---|
| 7 | Rp 5 jt | Dasar | 7 | 50,4 | 33,9 | 4,5 |
| 7 | Rp 5 jt | Bobot minimum 5% | 7 | 49,2 | 33,8 | 4,5 |
| 7 | Rp 5 jt | Batas sektor 40% | 7 | 36,1 | 33,5 | 2,4 |
| 7 | Rp 5 jt | Biaya beli + jual | 7 | 50,4 | 33,9 | 4,1 |
| 7 | Rp 5 jt | Semua | 7 | 36,1 | 33,5 | 3,0 |
| 10 | Rp 100 jt | Dasar | 9 | 53,8 | 34,8 | 4,1 |
| 10 | Rp 100 jt | Bobot minimum 5% | 8 | 53,1 | 34,8 | 4,8 |
| 10 | Rp 100 jt | Batas sektor 40% | **10** | 39,5 | 34,5 | 0,3 |
| 10 | Rp 100 jt | Biaya beli + jual | 9 | 52,5 | 34,8 | 3,4 |
| 10 | Rp 100 jt | Semua | 8 | 39,6 | 34,4 | 0,2 |

Brute force K=2 di bawah tiap kendala (optimum sejati yang dihitung ulang): Dasar 0,2966; bobot minimum 0,2966;
batas sektor 0,2963; biaya 0,2965; semua 0,2962. Keempat algoritma mencapai optimum itu pada setiap skenario dan tidak
ada yang melampauinya.

**Pembacaan:**
- **Batas sektor adalah kendala yang benar-benar mengubah portofolio.** Konsentrasi sektor turun dari ~50% ke ~36–40%,
  dengan biaya return ekspektasi sekitar 0,3–0,4 poin persentase. Pada modal Rp 100 juta, K=10 benar-benar memakai 10 saham.
  Return uji turun pada periode ini, tetapi itu satu lintasan pasar, bukan bukti bahwa kendalanya merugikan.
- **Bobot minimum nyaris tidak berefek pada Rp 5 juta**, karena lot yang mahal sudah mencegah posisi remah. Efeknya muncul
  pada modal besar (9 → 8 saham). Kendala ini **tidak membuat portofolio lebih tersebar**; ia justru membuang saham kecil.
  Untuk memaksa sebaran, kendala yang tepat adalah batas sektor atau jumlah saham minimum (belum diimplementasikan karena
  mengubah "paling banyak K" menjadi "tepat K").
- **Biaya transaksi** menurunkan return uji 0 sampai 0,7 poin persentase pada empat kondisi yang diuji (tarif 0,15% + 0,25%
  dari dana yang diinvestasikan) dan hanya sedikit mengubah jumlah saham. Median 10 seed bersifat bising, jadi selisih
  sekecil ini jangan dibaca sebagai efek yang pasti.

## 4. Yang belum dikerjakan

- Fase 1 dan Fase 2 belum diulang dengan kendala baru (parameter beku ditala tanpa kendala ini).
- Jumlah saham minimum (K_min), batas CVaR/drawdown, dan likuiditas (butuh data volume) belum diimplementasikan.
- Sektor Yahoo dapat berbeda dari klasifikasi IDX-IC dan bisa berubah bila data diunduh ulang.

## 5. Kendala total biaya transaksi (C7)

Dua kendala eksplisit untuk biaya transaksi. Pada `buat_problem` default-nya mati (`config.ANGGARAN_BIAYA_JUAL = False`, `config.BATAS_BIAYA = None`) agar hasil Fase 2 lama tetap identik, tetapi **GUI dan notebook GA-TS selalu mengaktifkan keduanya** (C7b dengan β = `config.BATAS_BIAYA_WAJIB` = 1%). Diaktifkan lewat `buat_problem(..., anggaran_biaya_jual=True, batas_biaya=...)`.

| Kendala | Bentuk | Ditegakkan oleh |
|---|---|---|
| **C7a** modal menutup biaya beli dan jual | $\sum_i c_i n_i + B_b(n) + B_j(n) \le D$, atau $\sum_i c_i\kappa_i n_i \le D$ dengan $\kappa_i = 1+f_b+f_j(1+\mu_i)$ | dekoder: lot = $\lfloor w_i^{*} D / (c_i \kappa_i) \rfloor$ |
| **C7b** batas total biaya (wajib di GUI dan notebook GA-TS, β = 1%) | $B_b(n) + B_j(n) \le \beta D$ | dekoder: bila $TC > \beta D$, semua lot dikalikan $s=\beta D/TC$ lalu dibulatkan ke bawah |

- $B_b = f_b \sum_i c_i n_i$ (biaya beli), $B_j = f_j \sum_i v_i (1+\mu_i)$ (biaya jual perkiraan pada nilai jual setelah satu tahun), $TC = B_b + B_j$.
- Alasan C7a: tanpa kendala ini seluruh modal bisa habis untuk saham dan biaya beli, sehingga tidak ada dana yang menutup biaya jual. Biaya jual tetap hanya dikurangkan **sekali** pada fungsi tujuan (tidak dihitung ganda).
- Fungsi tujuan, `Evaluator`, dan aturan Deb tidak berubah; kendala hanya mengecilkan jumlah lot yang boleh dibeli.
- Brute force K = 2 ikut memuat C7a dan C7b, sehingga optimum acuan tetap optimum sejati untuk masalah yang sama.
- Contoh dan dampaknya: `notebooks/GATS_Portofolio_LQ45.ipynb`, Bagian 2.4, 4, dan 13.2; hasil `hasil/csv/gats_kendala_biaya_total.csv`.
- Tes: `tests/test_kendala_tambahan.py` (bagian C7), termasuk bukti bahwa default mati tidak mengubah hasil Fase 2 sebelumnya.

- Dengan tarif riil (beli 0,1933%, jual 0,3933%), C7a membuat total biaya paling banyak ≈ 0,76% modal (dicek pada 3.000 kromosom acak, semua K dan modal Rp 5/20/100 juta), sehingga β = 1% tidak mengubah lot; ia baru menggigit bila tarif naik sekitar 1,3× atau lebih.
