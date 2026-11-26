# Self-Correcting RAG - CFO Invoice Reconciliation Agent

A production-focused reproduction of the ACL 2026 paper **Self-Correcting RAG** (*MMKP Context Selection + NLI-Guided MCTS*), applied to enterprise **Accounts Payable & CFO Invoice Reconciliation**.

Instead of standard RAG that crowds the context window with duplicate chunks and hallucinates financial numbers, this agent deduplicates evidence, generates multiple reasoning paths, and verifies every claim before approving or escalating.

---

## Architecture

```text
[ Incoming Invoice ]
        |
        v
[ Retrieve (20 docs) ]        (Hybrid: all-MiniLM-L6-v2 + Keyword Overlap)
        |
        v
[ MMKP Lite (5 docs) ]        (Drop duplicates > 0.85 sim; pick 1 per type: Invoice, PO, GRN, Contract, Email)
        |
        v
[ LLM: 3 Reasoning Paths ]    (Groq openai/gpt-oss-20b: Strict, Tolerant, Conservative)
        |
        v
[ Hybrid Verification ]       (Rule Check + cross-encoder/nli-deberta-v3-small)
        |
        v
[ Decision Gate ]             (Score >= 0.80 & no contradiction -> AUTO-APPROVE | Else -> FLAG TO HUMAN)
```

---

## Sample Results

| Invoice | Scenario | Decision | Faithfulness Score |
| :--- | :--- | :--- | :--- |
| `INV-2026-001` | Exact Match (`$12,000 == $12,000`) | **AUTO-APPROVE** | `0.81` |
| `INV-2026-002` | Mismatch (`$350` extra fuel surcharge) | **FLAG TO HUMAN** | `0.10` |

---

## Tech Stack

- **Backend:** FastAPI, Python, Pydantic
- **Frontend:** React, Vite
- **LLM:** Groq (`openai/gpt-oss-20b`)
- **Embeddings & NLI:** `sentence-transformers` (`all-MiniLM-L6-v2`), `cross-encoder/nli-deberta-v3-small`

---

## How to Run

### 1. Setup Environment
```powershell
pip install -r requirements.txt
```
Add your Groq API key to `.env` in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 2. Start Backend
```powershell
uvicorn backend.main:app --reload
```
Backend runs at `http://127.0.0.1:8000` (Swagger docs at `/docs`).

### 3. Start Frontend
```powershell
cd frontend
npm install
npm run dev
```
Frontend runs at `http://localhost:5173`.

