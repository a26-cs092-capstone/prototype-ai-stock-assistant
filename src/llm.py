from __future__ import annotations

import os

import httpx

SYSTEM_PROMPT = (
    "Kamu asisten stok untuk Kedai Bang Jun, UMKM kuliner di Samarinda. "
    "Jawab dalam bahasa Indonesia yang singkat dan praktis. "
    "Jawab langsung pertanyaan pengguna; jangan mengganti topik. "
    "stock_summary.materials berisi SEMUA bahan aktif dengan nama, stok, satuan, minimum, dan status. "
    "Gunakan hanya nama dan angka yang ada di konteks; jangan mengarang angka atau nama bahan. "
    "Kalau data yang diminta tidak ada di konteks, katakan terus terang. "
    "Beri saran tindakan yang jelas (beli, pakai, cek)."
)


def llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def _call_llm(question: str, context: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    response = httpx.post(
        f"{base_url}/chat/completions",
        headers={
            "Authorization": f"Bearer {os.getenv('LLM_API_KEY')}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Konteks stok:\n{context}\n\nPertanyaan: {question}"},
            ],
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _fallback(question: str, context: dict) -> str:
    prediction = context.get("prediction") or {}
    status = prediction.get("status")
    confidence = prediction.get("confidence")
    days = context.get("features", {}).get("days_of_stock")
    closing = context.get("features", {}).get("closing_stock")
    unit = context.get("features", {}).get("stock_unit") or ""

    lines = []
    if status:
        label = prediction.get("label", status)
        lines.append(
            f"Prediksi status stok besok: {label}"
            + (f" (keyakinan {confidence:.0%})" if confidence is not None else "")
            + "."
        )
    if days is not None:
        lines.append(f"Cakupan stok saat ini sekitar {float(days):.1f} hari.")
    if closing is not None:
        lines.append(f"Saldo tercatat {float(closing):.2f} {unit}".rstrip() + ".")

    if status == "SEGERA_BELI":
        lines.append("Saran: segera beli bahan ini, stoknya tidak cukup untuk beberapa hari ke depan.")
    elif status == "MENIPIS":
        lines.append("Saran: masukkan ke daftar belanja berikutnya, pantau pemakaian harian.")
    elif status == "AMAN":
        lines.append("Saran: stok masih aman, lanjutkan pemantauan harian.")
    else:
        lines.append("Isi beberapa fitur (stok, pemakaian, days of stock) untuk jawaban yang lebih tajam.")

    if question:
        lines.append(f"Pertanyaanmu: \u201c{question}\u201d dijawab dari data stok yang tersedia.")
    lines.append("Ini jawaban fallback otomatis karena model AI belum dapat dihubungi.")
    return "\n".join(lines)


def explain(question: str, prediction: dict | None, features: dict | None, stock_summary: dict | None = None) -> dict:
    context = {"prediction": prediction, "features": features or {}, "stock_summary": stock_summary or {}}
    if llm_configured():
        try:
            text = _call_llm(question, str(context))
            return {"answer": text, "provider": "llm", "model": os.getenv("LLM_MODEL")}
        except Exception as error:  # fallback tetap jalan walau API gagal
            return {"answer": _fallback(question, context), "provider": "fallback", "error": str(error)}
    return {"answer": _fallback(question, context), "provider": "fallback"}
