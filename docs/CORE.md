# Self-Correcting RAG: Core Architecture & Product Plan

> **Source Idea:** *Self-Correcting RAG: Enhancing Faithfulness via MMKP Context Selection and NLI-Guided MCTS*  
> **Product Goal:** A production-ready, HighRadius-style **CFO Invoice Reconciliation Agent** that eliminates hallucinations and provides auditable, grounded financial decisions.

---

## 1. What is the Problem? (Normal RAG Hallucinates)

Standard RAG ("Retrieve-then-Generate") fails in enterprise finance for two simple reasons:

1. **Context Crowding (Redundancy):** Standard Top-$K$ retrieval grabs the most similar chunks, which are often near-duplicates of the same information (e.g., 3 copies of the same vendor email or policy summary). This crowds out the actual critical evidence (e.g., the specific Purchase Order line item or tax amendment) due to token limits.
2. **Blind Generation (No Self-Check):** When key evidence is missing or ambiguous, the LLM guesses from memory or takes a shortcut—generating plausible-sounding but **factually wrong** numbers, dates, or approval decisions. In finance, a single hallucinated line item means paying the wrong amount or failing an audit.

---

## 2. What is the Core Solution?

Instead of "grab top-$K$ and hope for the best," we use a **two-stage self-correcting pipeline**:

1. **Smart Doc Selection (MMKP Lite):**
   - Group retrieved documents by semantic similarity (clustering).
   - Pick **at most one** representative from each cluster so we don't waste token budget on duplicates.
   - Maximize **information density** (relevance + diversity) within a strict token limit, ensuring all distinct pieces of evidence (e.g., Invoice + PO + Contract + Email Amendment) fit in the context.
2. **Self-Check with NLI (Natural Language Inference):**
   - Instead of accepting the LLM's first draft, generate multiple candidate reasoning paths (e.g., via tree search / branching).
   - Run a lightweight **NLI verifier** (e.g., `roberta-large-mnli`) on every claim against the retrieved documents.
   - Score each claim as **Entailed** (supported), **Neutral**, or **Contradicted** (hallucinated). Heavily penalize contradictions so bad reasoning paths are pruned immediately.
3. **Pick Highest Score (or Trigger Re-Retrieval):**
   - If a reasoning path has low entailment or contradictions, the agent backtracks or triggers a targeted follow-up retrieval for missing evidence.
   - Finally, select the reasoning path with the **highest faithfulness score**—guaranteeing every number and claim is grounded in source documents.

---

## 3. How We Use This in a HighRadius-Style CFO Invoice Reconciliation Agent

In Accounts Payable (AP), an agent must reconcile incoming **Invoices** against **Purchase Orders (POs)**, **Goods Receipts (GRNs)**, and **Vendor Contracts** before money leaves the building.

### The Workflow
1. **Ingest Invoice:** Extract vendor, line items, quantities, unit prices, tax, and total amount.
2. **Smart Context Selection (MMKP Lite):** Retrieve matching POs, GRNs, contract terms, and recent email amendments. Filter out duplicate/redundant chunks so every relevant document fits cleanly in the prompt.
3. **Reconcile & Self-Check (NLI-Guided):**
   - The agent compares Invoice vs. PO vs. GRN.
   - If there is a **mismatch** (e.g., price difference, quantity variance, missing PO), the agent **does not guess**.
   - It runs NLI verification against the contract/emails (e.g., *"Does the contract allow a 5% price variance or freight surcharge?"*).
   - If the first check fails or lacks evidence, it **self-corrects** by retrieving the missing addendum or exploring an alternative reconciliation path.
4. **Decision: Approve or Flag to Human:**
   - **Auto-Approve:** All line items match OR any variance is explicitly entailed/justified by a verified contract/email (high NLI faithfulness score).
   - **Flag to Human (HITL):** Unresolved contradiction or missing evidence after self-correction. The agent escalates to the AP/CFO team with exact cited evidence of *where* the mismatch occurred.

---

## 4. Evaluation Plan (Normal RAG vs. Self-Correcting RAG)

We will benchmark **Normal RAG** against **Self-Correcting RAG** on **100 realistic synthetic/curated invoices** (including clean matches, duplicate-heavy noise, price/quantity mismatches, and hidden contract amendments):

| Metric | What It Measures | Why It Matters to a CFO / Recruiter |
| :--- | :--- | :--- |
| **Faithfulness Rate** | % of agent claims/citations verified as *Entailed* by NLI (and 0% contradictions) | Proves the agent never fabricates numbers or policy rules. |
| **Reconciliation Accuracy** | % of invoices correctly classified (Approve vs. Flag) with the right mismatch reason | Measures core business correctness on complex multi-doc cases. |
| **Human-in-the-Loop (HITL) Rate** | % of invoices escalated to humans (and false-positive escalation rate) | Shows operational efficiency—auto-approving safe invoices while catching real anomalies. |

---

## 5. System Architecture

```text
+-------------------------------------------------------------------------+
|                    CFO INVOICE RECONCILIATION AGENT                     |
+-------------------------------------------------------------------------+

  [ Incoming Invoice ]
           |
           v
+---------------------+      +-----------------------------------------+
|  1. Hybrid          | ---> |  Vector DB + BM25                       |
|     Retriever       |      |  (POs, GRNs, Contracts, Vendor Emails)  |
+---------------------+      +-----------------------------------------+
           |
           v  (Raw Top-N Candidates)
+-------------------------------------------------------------------------+
|  2. Smart Doc Selector (MMKP Lite)                                      |
|     - Cluster similar chunks -> Keep 1 per cluster (remove duplicates)  |
|     - Pack highest-value diverse evidence under strict token budget     |
+-------------------------------------------------------------------------+
           |
           v  (Clean, Diverse Context)
+-------------------------------------------------------------------------+
|  3. Self-Correcting Reasoner (NLI-Guided Search)                        |
|                                                                         |
|     [ Generate Candidate ] ---> [ NLI Verifier (Entail / Contradict) ]  |
|            ^                                    |                       |
|            |____ (Contradiction / Missing) _____|                       |
|                  Backtrack or Re-Retrieve                               |
+-------------------------------------------------------------------------+
           |
           v  (Highest-Scoring Grounded Path)
+-------------------------------------------------------------------------+
|  4. Decision Gate                                                       |
|     - High Faithfulness + Match/Justified  --->  [ AUTO-APPROVE ]       |
|     - Unresolved Mismatch / Contradiction  --->  [ FLAG TO HUMAN ]      |
+-------------------------------------------------------------------------+
```

