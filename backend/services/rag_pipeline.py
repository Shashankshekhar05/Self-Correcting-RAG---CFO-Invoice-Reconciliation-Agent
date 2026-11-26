from typing import List, Tuple
from backend.models.schemas import (
    CandidatePath,
    InvoiceInput,
    ReconciliationResponse,
    SelectedDoc,
)


import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.models.schemas import (
    CandidatePath,
    InvoiceInput,
    ReconciliationResponse,
    SelectedDoc,
)

# Load embedding model once at module level
_EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy vectors."""
    denom = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if denom == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def _estimate_tokens(text: str) -> int:
    """Simple token count approximation (~1.3 tokens per word)."""
    return max(1, int(len(text.split()) * 1.3))


def retrieve_docs(invoice: InvoiceInput) -> List[dict]:
    """Retrieve top 20 candidate docs using keyword + embedding similarity."""
    # Load sample invoices and supporting docs (POs, GRNs, Contracts, Emails)
    docs: List[dict] = []

    invoices_path = _DATA_DIR / "sample_invoices.json"
    if invoices_path.exists():
        with open(invoices_path, "r", encoding="utf-8") as f:
            for inv in json.load(f):
                docs.append(
                    {
                        "doc_id": inv["invoice_id"],
                        "doc_type": "Invoice",
                        "vendor": inv.get("vendor", ""),
                        "po_number": inv.get("po_number"),
                        "text": (
                            f"Invoice {inv['invoice_id']} from {inv['vendor']}, "
                            f"PO: {inv.get('po_number')}, Total: ${inv['total_amount']}, "
                            f"Items: {inv.get('line_items', [])}"
                        ),
                    }
                )

    docs_path = _DATA_DIR / "sample_docs.json"
    if docs_path.exists():
        with open(docs_path, "r", encoding="utf-8") as f:
            docs.extend(json.load(f))

    # Build query string from incoming invoice
    query_text = (
        f"Invoice {invoice.invoice_id} Vendor {invoice.vendor} "
        f"PO {invoice.po_number or 'NONE'} Amount {invoice.total_amount} "
        f"Items {invoice.line_items}"
    )
    print(f"\n[retrieve_docs] Query: {query_text}")

    # Compute embeddings for query and all candidate docs
    query_vec = _EMBED_MODEL.encode(query_text, normalize_embeddings=True)
    doc_texts = [d["text"] for d in docs]
    doc_vecs = _EMBED_MODEL.encode(doc_texts, normalize_embeddings=True)

    query_terms = set(query_text.lower().split())
    scored_docs: List[dict] = []

    for idx, doc in enumerate(docs):
        emb_score = float(np.dot(query_vec, doc_vecs[idx]))
        doc_terms = set(doc["text"].lower().split())
        keyword_overlap = len(query_terms & doc_terms) / max(1, len(query_terms))

        # Combine embedding similarity (75%) + keyword overlap (25%)
        combined_score = 0.75 * emb_score + 0.25 * keyword_overlap
        scored_docs.append(
            {
                **doc,
                "relevance_score": round(combined_score, 4),
                "embedding": doc_vecs[idx],
            }
        )

    # Sort descending and return top 20
    scored_docs.sort(key=lambda x: x["relevance_score"], reverse=True)
    top_20 = scored_docs[:20]
    print(f"[retrieve_docs] Retrieved {len(top_20)} candidates (top score: {top_20[0]['relevance_score'] if top_20 else 0})")
    return top_20


def mmkp_select(candidates: List[dict], token_budget: int = 2000) -> List[SelectedDoc]:
    """Select best 5 diverse, non-redundant docs under a 2000-token budget."""
    print(f"\n[mmkp_select] Starting MMKP Lite on {len(candidates)} candidates (budget={token_budget} tokens)")

    # Step 1: Remove near-duplicates (cosine similarity > 0.85)
    unique_docs: List[dict] = []
    for cand in candidates:
        is_dup = False
        for kept in unique_docs:
            sim = _cosine_similarity(cand["embedding"], kept["embedding"])
            if sim > 0.85:
                print(
                    f"[mmkp_select] DROPPED duplicate '{cand['doc_id']}' ({cand['doc_type']}) "
                    f"— similarity {sim:.3f} > 0.85 with '{kept['doc_id']}'"
                )
                is_dup = True
                break
        if not is_dup:
            unique_docs.append(cand)

    # Step 2: Maximize diversity across evidence types (Invoice, PO, GRN, Contract, Email)
    target_types = ["Invoice", "PO", "GRN", "Contract", "Email"]
    selected: List[SelectedDoc] = []
    used_ids = set()
    used_tokens = 0

    # First pass: pick highest-scoring doc for each evidence type
    for doc_type in target_types:
        for doc in unique_docs:
            if doc["doc_id"] in used_ids or doc["doc_type"] != doc_type:
                continue
            tokens = _estimate_tokens(doc["text"])
            if used_tokens + tokens <= token_budget:
                selected.append(
                    SelectedDoc(
                        doc_id=doc["doc_id"],
                        doc_type=doc["doc_type"],
                        cluster_id=len(selected) + 1,
                        relevance_score=doc["relevance_score"],
                        snippet=doc["text"],
                    )
                )
                used_ids.add(doc["doc_id"])
                used_tokens += tokens
                print(
                    f"[mmkp_select] SELECTED '{doc['doc_id']}' ({doc_type}) | "
                    f"score={doc['relevance_score']} | tokens={tokens} (used={used_tokens}/{token_budget})"
                )
                break

    # Second pass: fill remaining slots up to 5 docs if budget allows
    for doc in unique_docs:
        if len(selected) >= 5:
            break
        if doc["doc_id"] in used_ids:
            continue
        tokens = _estimate_tokens(doc["text"])
        if used_tokens + tokens <= token_budget:
            selected.append(
                SelectedDoc(
                    doc_id=doc["doc_id"],
                    doc_type=doc["doc_type"],
                    cluster_id=len(selected) + 1,
                    relevance_score=doc["relevance_score"],
                    snippet=doc["text"],
                )
            )
            used_ids.add(doc["doc_id"])
            used_tokens += tokens
            print(
                f"[mmkp_select] SELECTED (fill) '{doc['doc_id']}' ({doc['doc_type']}) | "
                f"score={doc['relevance_score']} | tokens={tokens} (used={used_tokens}/{token_budget})"
            )

    print(f"[mmkp_select] Final selected: {len(selected)} docs, {used_tokens}/{token_budget} tokens\n")
    return selected


def generate_candidates(
    invoice: InvoiceInput, selected_docs: List[SelectedDoc], num_paths: int = 3
) -> List[CandidatePath]:
    """Generate 3 candidate reconciliation paths using Groq (llama-3.1-8b-instant)."""
    import os
    from dotenv import load_dotenv
    from groq import Groq

    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found in environment or .env file.")

    client = Groq(api_key=api_key)
    context_text = "\n".join(
        f"[{doc.doc_id} | {doc.doc_type}]: {doc.snippet}" for doc in selected_docs
    )

    strategies = [
        (1, "Strict Match", "Only approve if all amounts, quantities, and POs match 100% exactly."),
        (2, "Tolerant Match", "Allow up to 5% variance ONLY if the contract or email explicitly permits it."),
        (3, "Conservative", "If there is any doubt, missing document, or discrepancy, recommend flagging to human."),
    ]

    candidates: List[CandidatePath] = []
    for path_id, name, instruction in strategies[:num_paths]:
        prompt = (
            f"You are a CFO Invoice Reconciliation Agent.\n"
            f"Strategy ({name}): {instruction}\n\n"
            f"Invoice:\n{invoice.model_dump_json(indent=2)}\n\n"
            f"Evidence Documents:\n{context_text}\n\n"
            f"Write a concise 2-3 sentence reconciliation reasoning citing specific doc_ids."
        )
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        reasoning = ""
        for attempt in range(2):
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=200,
            )
            reasoning = (resp.choices[0].message.content or "").strip()
            if reasoning:
                break
            print(f"[generate_candidates] Path {path_id} ({name}) returned empty, retrying...")

        if not reasoning:
            reasoning = f"{name}: Unable to generate reasoning; recommend manual review for {invoice.invoice_id}."
        print(f"[generate_candidates] Path {path_id} ({name}): {reasoning}")
        candidates.append(
            CandidatePath(
                path_id=path_id,
                reasoning=reasoning,
                nli_label="NEUTRAL",
                nli_score=0.0,
                is_selected=False,
            )
        )

    return candidates


def _extract_total_amount(text: str) -> float | None:
    """Extract dollar total from a document snippet (e.g., 'Total: $12,000.00')."""
    import re

    match = re.search(r"Total:\s*\$([\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1).replace(",", ""))


def _run_rule_check(selected_docs: List[SelectedDoc]) -> Tuple[bool | None, float]:
    """Deterministic rule check comparing Invoice vs PO totals and surcharges."""
    inv_doc = next((d for d in selected_docs if d.doc_type == "Invoice"), None)
    po_doc = next((d for d in selected_docs if d.doc_type == "PO"), None)

    if not inv_doc or not po_doc:
        return None, 0.0

    inv_total = _extract_total_amount(inv_doc.snippet)
    po_total = _extract_total_amount(po_doc.snippet)

    if inv_total is None or po_total is None:
        return None, 0.0

    has_extra_surcharge = (
        "surcharge" in inv_doc.snippet.lower()
        and "surcharge" not in po_doc.snippet.lower()
    )

    if abs(inv_total - po_total) < 0.01 and not has_extra_surcharge:
        print(f"[rule_check] MATCH: invoice_total={inv_total} == po_total={po_total} -> rule_score=0.92")
        return True, 0.92

    print(
        f"[rule_check] MISMATCH: invoice_total={inv_total} vs po_total={po_total}, "
        f"extra_surcharge={has_extra_surcharge} -> rule_score=0.10"
    )
    return False, 0.10


def nli_verify(
    candidates: List[CandidatePath], selected_docs: List[SelectedDoc]
) -> List[CandidatePath]:
    """Hybrid verification: deterministic rule check + cross-encoder/nli-deberta-v3-small."""
    from sentence_transformers import CrossEncoder

    nli_model = CrossEncoder("cross-encoder/nli-deberta-v3-small")
    # Label mapping for cross-encoder/nli-deberta-v3-small: 0=contradiction, 1=entailment, 2=neutral
    full_premise = "\n".join(
        f"[{doc.doc_id} | {doc.doc_type}]: {doc.snippet}" for doc in selected_docs
    )
    rule_match, rule_score = _run_rule_check(selected_docs)

    verified: List[CandidatePath] = []
    for cand in candidates:
        claims = [s.strip() for s in cand.reasoning.split(".") if s.strip()]
        if not claims or not full_premise:
            verified.append(cand)
            continue

        claim_scores = []
        has_contradiction = False

        pairs = [(full_premise, claim) for claim in claims]
        logits = nli_model.predict(pairs)
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        for idx in range(len(claims)):
            p_contra, p_entail, p_neutral = probs[idx]

            if p_contra > 0.5:
                has_contradiction = True
                score = max(0.0, float(p_entail) - 1.5 * float(p_contra))
            else:
                score = float(p_entail) + 0.2 * float(p_neutral) - 1.0 * float(p_contra)
                score = max(0.0, min(1.0, score))

            claim_scores.append(score)

        nli_score = float(np.mean(claim_scores)) if claim_scores else 0.0
        final_score = (
            round((0.70 * rule_score) + (0.30 * nli_score), 4)
            if rule_match is not None
            else round(nli_score, 4)
        )

        if rule_match is True:
            label = "ENTAILMENT"
        elif rule_match is False:
            label = "CONTRADICTION"
        else:
            label = "CONTRADICTION" if has_contradiction else ("ENTAILMENT" if final_score >= 0.80 else "NEUTRAL")

        print(
            f"[nli_verify] Path {cand.path_id} | label={label} | "
            f"nli_score={nli_score:.4f} | final_score={final_score:.4f}"
        )
        verified.append(
            CandidatePath(
                path_id=cand.path_id,
                reasoning=cand.reasoning,
                nli_label=label,
                nli_score=final_score,
                is_selected=False,
            )
        )

    return verified


def decide_approve_or_flag(
    verified_candidates: List[CandidatePath],
) -> Tuple[str, float, str]:
    """Pick highest faithfulness_score candidate and decide AUTO-APPROVE or FLAG TO HUMAN."""
    if not verified_candidates:
        return "FLAG TO HUMAN", 0.0, "No candidate reasoning paths generated."

    best = max(verified_candidates, key=lambda c: c.nli_score)
    best.is_selected = True

    for c in verified_candidates:
        print(
            f"[decide_approve_or_flag] Candidate {c.path_id}: score={c.nli_score:.4f}, "
            f"label={c.nli_label}, selected={c.is_selected}"
        )

    if best.nli_score >= 0.80 and best.nli_label != "CONTRADICTION":
        decision = "AUTO-APPROVE"
        reason = f"Verified Path #{best.path_id} (score {best.nli_score:.2f}): {best.reasoning}"
    else:
        decision = "FLAG TO HUMAN"
        reason = (
            f"Flagged on Path #{best.path_id} (score {best.nli_score:.2f}, {best.nli_label}): "
            f"{best.reasoning}"
        )

    print(f"[decide_approve_or_flag] FINAL DECISION: {decision} | Score: {best.nli_score:.4f}")
    return decision, best.nli_score, reason


def run_reconciliation_pipeline(invoice: InvoiceInput) -> ReconciliationResponse:
    """End-to-end Self-Correcting RAG reconciliation pipeline."""
    raw_docs = retrieve_docs(invoice)
    selected_docs = mmkp_select(raw_docs)
    candidates = generate_candidates(invoice, selected_docs)
    verified = nli_verify(candidates, selected_docs)

    if verified and all(c.nli_score < 0.60 for c in verified):
        print("[run_reconciliation_pipeline] All 3 paths scored < 0.60. Retrying generation + NLI verification...")
        candidates = generate_candidates(invoice, selected_docs)
        verified = nli_verify(candidates, selected_docs)

    decision, faithfulness_score, reason = decide_approve_or_flag(verified)
    return ReconciliationResponse(
        invoice_id=invoice.invoice_id,
        selected_docs=selected_docs,
        candidate_paths=verified,
        decision=decision,
        faithfulness_score=faithfulness_score,
        reason=reason,
    )

