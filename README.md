# AI Stock Assistant - Kedai Bang Jun

Prototype layanan AI untuk memprediksi status stok bahan baku H+1 dan menjelaskan
kondisi persediaan dalam bahasa manusia.

Repo ini adalah bagian AI dari capstone A26-CS092. Frontend-nya berada di
[web-kedai-bang-jun](https://github.com/a26-cs092-capstone/web-kedai-bang-jun) dan
backend fullstack-nya di
[prototype_Web-BangJun](https://github.com/a26-cs092-capstone/prototype_Web-BangJun).

## Masalah yang diselesaikan

Kedai Bang Jun mencatat stok bahan baku secara manual. Pemilik baru tahu bahan
habis setelah kejadian, bukan sebelumnya. Model di repo ini menjawab dua hal:

1. **Prediksi**: status stok tiap bahan untuk besok (`AMAN`, `MENIPIS`,
   `SEGERA_BELI`) berdasarkan pemakaian dan saldo hari ini.
2. **Penjelasan**: asisten yang menerjemahkan angka stok dan prediksi menjadi
   kalimat yang bisa ditindaklanjuti, memakai model generatif bila API key
   tersedia dan fallback berbasis aturan bila tidak.

## Sumber data

Data berasal dari tim Data Science capstone A26-CS092:
[ds_kedai_bang_jun](https://github.com/a26-cs092-capstone/ds_kedai_bang_jun).

- `data/train.csv` dan `data/test.csv` adalah salinan `02_OUTPUT/train.csv` dan
  `02_OUTPUT/test.csv`, split temporal bawaan tim DS (train = periode lebih awal,
  test = periode lebih baru).
- 69 bahan baku, 90 hari, 4.800 transaksi sintetis (7 Sep - 5 Des 2026).
- Label `target_stock_status_next_day` dibentuk dari aturan simulasi tim DS:
  `SEGERA_BELI` bila cakupan stok <= 2 hari, `MENIPIS` bila > 2 sampai 5 hari,
  `AMAN` bila > 5 hari. Ambang ini asumsi, bukan kebijakan pemilik.

## Sumber data dan library

- Data: [ds_kedai_bang_jun](https://github.com/a26-cs092-capstone/ds_kedai_bang_jun) (tim Data Science A26-CS092), file `02_OUTPUT/train.csv` dan `test.csv`.
- Scikit-learn (https://scikit-learn.org), pandas (https://pandas.pydata.org), NumPy (https://numpy.org) untuk pemodelan dan preprocessing.
- FastAPI (https://fastapi.tiangolo.com), Uvicorn (https://www.uvicorn.org) untuk REST API.
- httpx (https://www.python-httpx.org) untuk memanggil API model generatif.
- joblib (https://joblib.readthedocs.io) untuk menyimpan pipeline model.
- API model generatif: OpenRouter (https://openrouter.ai) dengan endpoint kompatibel OpenAI; model dipilih lewat `LLM_MODEL`.

## Preprocessing

1. Buang kolom audit dan target masa depan: `target_date`,
   `target_days_of_stock_next_day`, `target_label_basis_next_day`, dan target itu
   sendiri. `ingredient_id`/`ingredient_name` juga tidak dipakai sebagai prediktor
   (temuan tim DS: tidak membantu generalisasi).
2. Kolom numerik: imputasi median + standardisasi.
3. Kolom kategorikal (`category`, `stock_unit`, `current_stock_status`,
   `current_label_basis`, `source_status`): imputasi nilai terbanyak + one-hot
   encoding (nilai tak dikenal diabaikan).

## Perbandingan model

Dua model dilatih pada data train yang sama, dievaluasi pada test temporal yang
sama, dengan metrik yang sama (macro F1 sebagai metrik utama karena kelas
`SEGERA_BELI` paling sedikit).

| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall | Weighted F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.7644 | 0.6164 | 0.5916 | 0.7205 | 0.7931 |
| **Random Forest** | **0.8449** | **0.7149** | **0.6904** | **0.7501** | **0.8528** |

Data uji: 1.863 baris (test temporal), data latih: 4.262 baris. Metrik dari
`models/metrics.json` yang dihasilkan `python -m src.train_compare`.

**Model terpilih: Random Forest.** Alasannya: Macro F1 lebih tinggi 0.10 poin
dan accuracy juga lebih baik. Macro F1 dipilih sebagai metrik utama karena kelas
`SEGERA_BELI` paling sedikit (95 dari 1.863 sampel uji); accuracy saja bisa
menyembunyikan model yang buruk di kelas langka.

Hasil per kelas untuk Random Forest:

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| AMAN | 0.961 | 0.877 | 0.917 | 1.384 |
| MENIPIS | 0.628 | 0.794 | 0.701 | 384 |
| SEGERA_BELI | 0.482 | 0.579 | 0.526 | 95 |

Keterbatasan yang jujur: `SEGERA_BELI` masih lemah (F1 0.526) karena sampelnya
sedikit dan labelnya berasal dari aturan simulasi. Model ini cukup untuk demo
peringatan dini, belum untuk keputusan operasional.

## API

Base URL saat dijalankan lokal: `http://localhost:8000`

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/health` | status layanan |
| GET | `/model/info` | metrik model terpilih dan daftar kelas |
| POST | `/predict` | prediksi status H+1 dari fitur satu bahan |
| POST | `/assistant` | tanya-jawab stok, memakai prediksi bila fitur dikirim dan ringkasan persediaan bila `stock_summary` dikirim |

Contoh prediksi:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"category": "Protein", "stock_unit": "kg", "opening_stock": 2.5, "purchase_qty": 2.4, "used_qty": 2.4, "damaged_qty": 0, "closing_stock": 2.5, "avg_daily_usage_7d": 2.4, "avg_daily_usage_30d": 2.4, "avg_daily_usage_reference": 2.4, "days_of_stock": 1.02, "current_stock_status": "SEGERA_BELI", "current_label_basis": "AVG_7D", "source_status": "PEMETAAN_WAWANCARA", "is_synthetic": true}}'
```

Contoh asisten:

```bash
curl -X POST http://localhost:8000/assistant \
  -H "Content-Type: application/json" \
  -d '{"question": "Bahan apa yang harus dibeli besok?", "features": {"days_of_stock": 1.02, "closing_stock": 2.5, "category": "Protein", "stock_unit": "kg"}}'
```

`/assistant` juga menerima `stock_summary` dari frontend, misalnya:

```json
{
  "question": "Bagaimana kondisi stok saat ini?",
  "stock_summary": {
    "total": 69, "risk": 8, "safe": 5, "watch": 56,
    "critical": [{ "name": "Ayam fillet", "stock": 2.515, "unit": "kg", "minimum": 10, "status": "Kritis" }]
  }
}
```

## Asisten stok

`/assistant` memakai urutan berikut:

1. Jika `LLM_API_KEY` diatur, panggil API model generatif (endpoint kompatibel
   OpenAI, misalnya Groq/Gemini/OpenRouter) dengan konteks prediksi.
2. Jika tidak ada key atau panggilan gagal, jawab dengan fallback deterministik
   dari model dan aturan stok, jadi demo tetap berjalan tanpa key.

Variabel lingkungan ada di `.env.example`. Jangan commit `.env`.

## Menjalankan

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train_compare      # latih ulang, tulis models/ dan metrics
uvicorn src.main:app --reload    # http://localhost:8000/docs
```

## Deployment

- Layanan live: https://prototype-ai-stock-assistant.vercel.app
- Di-deploy sebagai container Vercel dari `Dockerfile` di repo ini
  (`vercel deploy --prod`). Model dilatih saat build, jadi artifact besar tidak
  perlu masuk repo.
- Environment produksi: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (provider
  kompatibel OpenAI; contoh yang dipakai: OpenRouter dengan model gratis).
  Tanpa key, `/assistant` tetap menjawab dengan fallback.
- Backend fullstack memanggil layanan ini lewat `AI_SERVICE_URL` dan meneruskan
  `/api/v1/ai/*`.

## Struktur

```text
data/            train.csv, test.csv (dari repo DS)
models/          pipeline terpilih + metrics.json (hasil training)
src/features.py  pemilihan fitur, target, dan kolom kategorikal
src/train_compare.py  latih dan bandingkan model, simpan yang terbaik
src/predict.py   loader dan inferensi
src/llm.py       integrasi model generatif + fallback
src/main.py      aplikasi FastAPI
tests/           uji API dasar
```

## Batasan

- Data dan label adalah simulasi; metrik tidak membuktikan performa di kedai nyata.
- Ambang 2 dan 5 hari adalah asumsi simulasi.
- Model hanya memakai fitur yang sudah tersedia di snapshot harian.
