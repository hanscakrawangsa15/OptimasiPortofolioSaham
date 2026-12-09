# DE–VNS EAS — hasil dan reproduksi

## Integrasi
Paket overlay untuk repository OptimasiPortofolioSaham dengan implementasi GA–TS dan kendala biaya transaksi C7. Pertahankan struktur folder. `src/runner.py` adalah runner bersama dengan registrasi DEVNS; bila runner lokal sudah berubah, gabungkan perubahan registrasi saja, jangan menimpa pekerjaan anggota lain. Tidak ada perubahan GUI, decoder, fitness, config atau GA–TS. Gunakan `DEVNS terpilih` untuk parameter beku. File V1 dan patch tidak diperlukan.

## Cara menjalankan
Dari root repository dengan environment dan dependensi proyek yang sudah terpasang:

```powershell
python -m pytest tests -q
python src/eksperimen_devns.py --smoke
python src/eksperimen_devns.py --workers 1
```

Baris terakhir opsional untuk reproduksi penuh (menulis ulang CSV DE–VNS); hasil penuh sudah disertakan. `--smoke` menulis ke `hasil/csv/devns_smoke`, tidak mengganti hasil penuh. `--workers 1` aman untuk memulai; jumlah worker dapat disesuaikan. Notebook `notebooks/DEVNS_Portofolio_LQ45.ipynb` sudah dieksekusi dan menyimpan output; untuk menjalankan ulang, pilih kernel Python environment proyek (memerlukan Jupyter/ipykernel). Notebook membaca CSV, bukan menjalankan kembali 1.640 run. Analisis notebook tidak bergantung pada integrasi GUI.

## Desain
DE/rand/1/bin (pop 100, F 0,1, CR 0,5) + VNS periodik pada incumbent. N1 tambah/kurangi/transfer lot (termasuk aset baru jika slot tersedia), N2/N3 pertukaran satu/dua aset. Shaking diikuti refinement batch N1, seleksi Deb, reset ke neighborhood pertama jika berhasil; reintegrasi ke populasi. Trace opsional tidak mengubah hasil. Ablasi tanpa N1 juga menghapus refinement N1; N2/N3 tetap diikuti refinement N1 jika aktif. Ini adaptasi Kovačević dkk. (2014), DOI 10.1016/j.cor.2013.12.009; Paldrak dkk. (2016), DOI 10.1109/CEC.2016.7744115; Akbay dkk. (2020), DOI 10.1016/j.knosys.2020.105944, bukan reproduksi persis algoritma ketiganya.

## Protokol
Mengikuti ETS dan notebook GA–TS: Rp5 juta, pengali risiko 1,5, anggaran 20.000 evaluasi, biaya beli 0,1933% dan jual 0,3933%, C7a aktif dan C7b tidak aktif kecuali eksperimen C7b. Grid VNS interval 5/10/20, kuota 100/200, batch 10; 30 seed 100–129 pada jendela 1 K=7; median dalam toleransi 0,001 kemudian std terkecil. Grid tetap enam titik (tidak diperluas); konfigurasi 5/100 dan 5/200 menghasilkan ringkasan identik; dipilih 5/100. Kasus tetap 5 K × 30 seed × 2 algoritma; walk-forward 5 jendela × 5 K × 10 seed × 2 algoritma; ablasi 5 varian × 2 K × 30 seed; sensitivitas 5 tarif × 3 K × 20 seed; C7 7 skenario × 2 K × 20 seed. Total 1.860 baris run termasuk 220 hasil digunakan kembali, 1.640 run aktual (32,8 juta evaluasi). Brute force terpisah. DE kasus tetap identik dengan 150 hasil DE pada eksperimen GA–TS (R toleransi 1e-12, lot identik). Semua hasil utama layak. `C7 mati` hanya mematikan reservasi biaya jual, bukan menghapus tarif.

## Hasil
- Kasus tetap (median R DE/DEVNS dalam persen): K2 29,2874/29,2874; K3 31,8263/31,8263; K5 33,6316/33,6316; K7 33,6280/33,6280; K10 33,5339/33,5742. Pasangan 25 menang, 98 seri, 27 kalah. K2 mencapai referensi brute force 30/30 untuk kedua algoritma.
- Walk-forward in-sample 104 menang, 117 seri, 29 kalah; median DE–VNS unggul pada 14/25 skenario, setara pada 11. Wilcoxon dua sisi berpasangan, toleransi seri 1e-9, Holm terpisah untuk 5 kasus tetap dan 25 walk-forward. Dua skenario signifikan setelah Holm: jendela 2 K5 dan jendela 4 K7 (p=0,048828125). Tidak ada kasus tetap signifikan setelah koreksi.
- Out-of-sample: kasus tetap 19 menang/98 seri/33 kalah; walk-forward 57/117/76. Tidak ada bukti peningkatan kinerja data uji secara konsisten.
- Trace kasus tetap: 5.550 panggilan VNS, 590 perbaikan diterima (fase N1 549, N2 39, N3 2). Kandidat dengan lot identik terhadap acuan lokal 4.682/189.295 (2,47%); walk-forward 5.821/314.214 (1,85%). Ukuran ini bukan jumlah solusi unik global. Porsi evaluasi VNS sekitar 6,3%. N1 dominan tetapi hitungan berdasarkan fase shaking, bukan efek kausal murni. Ablasi K10: median lengkap 33,5742%, tanpa N1 33,5266%, tanpa N2 33,5443%, tanpa N3 33,5623%, tanpa VNS 33,5339%. K7 median sama semua.
- Median detik kasus tetap DE 0,213/DEVNS 0,399; walk-forward 0,202/0,351. Deskriptif (run paralel, trace pada kasus tetap), bukan benchmark CPU terkontrol.
- Sensitivitas K7 median R turun dari 34,1344% (tarif nol) ke 32,0803% (4x). C7b K7 dari 32,7214% (beta 0,6%) ke 15,5045% (beta 0,2%). Kelayakan seluruh run tetap 100%.

## Keterbatasan dan interpretasi
DE–VNS kompetitif; manfaat paling jelas pada sebagian skenario historis in-sample, bukan superioritas universal. Jendela tumpang tindih; jendela 1 dipakai tuning dengan seed berbeda, sehingga bukan validasi independen penuh. Pengujian baseline DE memakai parameter ETS yang tidak ditala ulang dengan biaya, konsisten dengan protokol eksperimen GA–TS. Biaya beli masuk anggaran dan pengurangan kas, biaya jual dikurangkan eksplisit dari R; konfirmasi definisi return neto penuh bersama kelompok, karena evaluator bersama tidak diubah. Out-of-sample memakai nilai portofolio historis, bukan prediksi keuntungan masa depan. Full suite di lingkungan audit: 231 passed, 1 skipped; GUI tidak diuji karena Streamlit tidak terpasang. Pengujian terkait: 63 passed. Jalankan kembali seluruh pengujian setelah integrasi lokal.
