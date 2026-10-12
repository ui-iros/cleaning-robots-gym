# Panduan Lisensi dan Rilis PyPI

Proyek: `cleaning-robots-gym`, tim IROS Lab, Fasilkom Universitas Indonesia.
Versi berikutnya yang disiapkan: `0.1.0a2`. Environment: `CleaningRobots-v0`.
Versi `0.1.0a1` sudah digunakan untuk instalasi awal; jangan menimpa rilis itu.
Menyiapkan file di repo tidak otomatis mengunggah package ke PyPI.

## 1. Sepakati Lisensi dan Identitas

Repo menggunakan MIT, dengan copyright `Cleaning Robots Gym contributors`.
Nama lab dan afiliasi dicantumkan di README. Afiliasi ini tidak menetapkan siapa
yang secara hukum memiliki semua kontribusi. Tim perlu memastikan hak atas kode
dan kesesuaian dengan ketentuan institusi sebelum publikasi. Bila pemegang hak
yang benar adalah institusi, sesuaikan baris copyright berdasarkan keputusan tim.

MIT mengizinkan penggunaan, modifikasi, distribusi, dan penggunaan komersial,
dengan syarat mempertahankan copyright dan teks lisensi. Permintaan sitasi paper
sebaiknya ditulis terpisah; MIT tidak mewajibkan sitasi akademik.

File yang sudah disiapkan:

- `LICENSE`: teks MIT.
- `pyproject.toml`: nama, versi alpha, metadata lisensi, dan URL repo.
- `.github/workflows/publish.yml`: build, validasi, dan Trusted Publishing.
- `.github/workflows/ci.yml`: pemeriksaan package pada push dan pull request.
- `CHANGELOG.md`: catatan perubahan rilis.

## 2. Periksa Package Lokal

Jalankan dari root repo dengan Python 3.10 atau lebih baru:

```powershell
python -m pip install --upgrade build twine
python -m build --outdir dist/0.1.0a2
python -m twine check --strict dist/0.1.0a2/*
python scripts/check_distribution.py dist/0.1.0a2
```

Gunakan subfolder sesuai versi agar arsip rilis lama tidak tercampur. Jangan
mengunggah semua arsip lama ketika merilis versi baru.

Uji wheel dalam virtual environment baru, bukan hanya import dari source:

```powershell
python -m venv .release-venv
$releaseWheel = (Get-ChildItem dist/0.1.0a2/*.whl).FullName
.\.release-venv\Scripts\python.exe -m pip install "${releaseWheel}[video]"
$env:SDL_VIDEODRIVER = "dummy"
$env:SDL_AUDIODRIVER = "dummy"
.\.release-venv\Scripts\python.exe -I scripts/check_installation.py --video
```

Pemeriksaan mencakup API Gymnasium, reset/step, determinisme seed, konfigurasi
yang masuk ke wheel, frame RGB, dan pembuatan MP4 oleh RecordVideo. Pemeriksaan
ini tidak menggantikan verifikasi persamaan MDP dan reproduksi hasil paper.

## 3. Masukkan Perubahan ke GitHub

Commit dan push file package, scripts, dokumentasi, metadata, lisensi, dan
`.github/workflows/` ke `ui-iros/cleaning-robots-gym`. `logs/`, virtual environment,
dan `dist/` diabaikan Git. Pastikan branch lokal tersinkron dengan repo yang benar;
gunakan pull request sesuai proses tim. Jangan membuat release dari kode lama
yang belum berisi file baru ini.

Di tab Actions, pastikan workflow `Check Python package` berhasil sebelum rilis.
Workflow akan mengecek versi Python 3.10, 3.11, dan 3.12 serta Windows 3.12.

## 4. Buat GitHub Environments

Di GitHub repo, buka Settings -> Environments -> New environment:

- Buat `testpypi` untuk percobaan.
- Buat `pypi` untuk rilis publik.

Untuk `pypi`, tambahkan required reviewer dari maintainer lab bila fitur tersebut
tersedia. Batasi deployment pada tag rilis `v*` dan pengaturan perlindungan tag
sesuai proses tim. Environment publishing harus sama persis dengan nama yang
diisi dalam formulir PyPI. Ini adalah environment GitHub, bukan virtualenv Python.

## 5. Daftarkan Trusted Publisher

Buat akun PyPI dan TestPyPI, verifikasi email, serta penuhi persyaratan keamanan
akun yang diminta layanan. Akun kedua layanan terpisah.

Untuk project baru, gunakan halaman account Publishing / pending publisher.
Untuk project yang sudah ada dan dimiliki tim, gunakan halaman project Publishing.
Nama project harus tersedia atau dimiliki tim; pending publisher tidak memesan nama.

| Kolom | TestPyPI | PyPI |
| --- | --- | --- |
| PyPI Project Name | `cleaning-robots-gym` | `cleaning-robots-gym` |
| Owner | `ui-iros` | `ui-iros` |
| Repository name | `cleaning-robots-gym` | `cleaning-robots-gym` |
| Workflow name | `publish.yml` | `publish.yml` |
| Environment name | `testpypi` | `pypi` |

Workflow name adalah nama file, bukan judul workflow atau path lengkap.
Jangan menambahkan API token PyPI ke repo. Workflow menggunakan OIDC melalui
Trusted Publishing; hanya job upload yang memiliki izin `id-token: write`.

## 6. Jalankan Percobaan TestPyPI

Setelah workflow tersedia di default branch, buka GitHub Actions -> Publish Python
package -> Run workflow. Pilih branch yang ingin diuji lalu jalankan.
Pemicu manual ini hanya mengunggah ke TestPyPI. Periksa job build dan testpypi.

Setelah berhasil, uji download dari TestPyPI dengan environment baru:

```powershell
python -m venv .testpypi-venv
.\.testpypi-venv\Scripts\python.exe -m pip install "gymnasium>=0.29.1,<1.3.0" numpy PyYAML
.\.testpypi-venv\Scripts\python.exe -m pip install --index-url https://test.pypi.org/simple/ --no-deps cleaning-robots-gym==0.1.0a2
.\.testpypi-venv\Scripts\python.exe -I scripts/check_installation.py
```

Dependencies diinstal dari PyPI biasa; `--no-deps` menghindari pencarian dependency
di TestPyPI. Kedua layanan tidak berbagi file rilis.

## 7. Terbitkan Rilis Alpha ke PyPI

Setelah tim menyetujui lisensi, pemeriksaan, dan kode pada commit rilis:

1. Pastikan `version = "0.1.0a2"` di `pyproject.toml` dan changelog sudah sesuai.
2. Buka GitHub Releases -> Draft a new release.
3. Buat tag `v0.1.0a2` pada commit yang sudah diuji.
4. Tandai sebagai pre-release, isi catatan perubahan, lalu Publish release.
5. Tunggu job build dan pypi; setujui deployment bila required reviewer digunakan.

Publish release memicu upload ke PyPI. Menyimpan draft release tidak memicu upload.
Workflow menolak tag yang tidak sama dengan `v` + versi di `pyproject.toml`.

Setelah berhasil, pengguna dapat menginstal:

```powershell
python -m pip install cleaning-robots-gym==0.1.0a2
```

Pre-release perlu diminta secara eksplisit, misalnya dengan versi tepat atau
`pip install --pre cleaning-robots-gym`. Rilis alpha tidak berarti benchmark
jurnal sudah final.

## 8. Perbarui Versi Berikutnya

| Perubahan | Contoh versi package |
| --- | --- |
| Iterasi alpha berikutnya | `0.1.0a2`, `0.1.0a3` |
| Mendekati stabil, diuji lebih luas | `0.1.0b1`, kemudian `0.1.0rc1` |
| Rilis awal yang sudah diperiksa | `0.1.0` |
| Perbaikan bug yang kompatibel | `0.1.1` |
| Fitur baru yang kompatibel | `0.2.0` |
| API stabil dengan komitmen kompatibilitas | `1.0.0` |

Untuk setiap rilis: ubah versi di `pyproject.toml`, perbarui changelog dan contoh
versi di README, commit/push, jalankan checks serta TestPyPI bila diperlukan,
lalu buat GitHub release dengan tag yang cocok. Versi/file yang sudah diunggah
tidak boleh ditimpa. Untuk perbaikan, terbitkan versi baru. Jangan menghapus
release hanya untuk mencoba menggunakan ulang nama file.

Versi package dan versi environment berbeda. Perubahan dokumentasi atau tooling
dapat menaikkan versi package tanpa mengubah `CleaningRobots-v0`. Setelah benchmark
v0 dibekukan, perubahan substantif reward, dinamika transisi, observation/action
space, atau default konfigurasi benchmark harus diperlakukan sebagai perubahan
benchmark dan direncanakan sebagai environment baru, misalnya `CleaningRobots-v1`.
Jangan mengubah benchmark jurnal diam-diam sambil tetap mengklaim hasil identik.
Catat versi package dan commit yang digunakan untuk setiap eksperimen paper.

## Status yang Masih Harus Diperiksa

Pemeriksaan lokal pada 12 Oktober 2026 berhasil: build wheel dan sdist,
`twine check --strict`, isi arsip (config dan lisensi), serta instalasi wheel
di virtualenv baru. Pada Windows/Python 3.11 dengan Gymnasium 1.4.0, pemeriksaan
API Gymnasium, determinisme seed, frame RGB, dan ekspor MP4 RecordVideo berhasil.
Import berasal dari `site-packages`, bukan package di checkout. Hasil tersebut
milik pemeriksaan awal `0.1.0a1`; dependency Gymnasium `0.1.0a2` kini dibatasi
ke versi di bawah 1.3 agar sesuai dengan rentang Stable-Baselines3 2.7.
Python 3.10/3.12 dan Linux masih perlu dikonfirmasi oleh workflow CI.

- Kesesuaian seluruh persamaan MDP, distribusi awal, rewards, dan konfigurasi dengan paper.
- Reproduksi eksperimen training/evaluasi dan kompatibilitas saved model lama.
- Persetujuan lisensi serta pemegang copyright oleh tim yang berwenang.
- Ketersediaan nama PyPI, akun, permissions, environments, dan Trusted Publisher.
- Keberhasilan workflow di GitHub dan instalasi dari TestPyPI/PyPI.

Persiapan lokal tidak memverifikasi pengaturan akun dan permissions GitHub/PyPI.

## Referensi

- https://docs.pypi.org/trusted-publishers/using-a-publisher/
- https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/
- https://packaging.python.org/en/latest/tutorials/packaging-projects/
- https://packaging.python.org/en/latest/discussions/versioning/
- https://choosealicense.com/licenses/mit/
