import React, { useState } from "react";

const API_URL = "http://127.0.0.1:8000/api/reconcile";

const DEFAULT_INVOICE = JSON.stringify(
  {
    invoice_id: "INV-2026-001",
    vendor: "Acme Cloud Services",
    po_number: "PO-1001",
    total_amount: 12000.0,
    currency: "USD",
    line_items: [
      { description: "Enterprise Cloud Hosting - Q1", qty: 1, unit_price: 12000.0 },
    ],
  },
  null,
  2
);

export default function App() {
  const [invoiceJson, setInvoiceJson] = useState(DEFAULT_INVOICE);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [expandedPaths, setExpandedPaths] = useState({});

  const toggleExpand = (pathId) => {
    setExpandedPaths((prev) => ({ ...prev, [pathId]: !prev[pathId] }));
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => setInvoiceJson(ev.target.result);
    reader.readAsText(file);
  };

  const handleReconcile = async () => {
    setError("");
    setLoading(true);
    try {
      const payload = JSON.parse(invoiceJson);
      const res = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errText = await res.text();
        throw new Error(`API error (${res.status}): ${errText}`);
      }
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to reconcile invoice.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <header className="header">
        <h1>CFO Invoice Reconciliation Agent</h1>
        <p className="subtitle">Self-Correcting RAG (MMKP Lite + NLI Verification)</p>
      </header>

      <main className="container">
        {/* 1. Upload Invoice Box */}
        <section className="card">
          <h2>1. Upload Invoice</h2>
          <textarea
            className="input-box"
            rows={8}
            placeholder="Paste invoice JSON here or upload a .json file..."
            value={invoiceJson}
            onChange={(e) => setInvoiceJson(e.target.value)}
          />
          <div className="actions">
            <input type="file" accept=".json" onChange={handleFileUpload} />
            <button className="primary-btn" onClick={handleReconcile} disabled={loading}>
              {loading ? "Reconciling..." : "Reconcile Invoice"}
            </button>
          </div>
          {error && <p className="error-text">{error}</p>}
        </section>

        {/* 2. Show Selected Docs */}
        <section className="card">
          <h2>2. Selected Docs (MMKP Lite — {result?.selected_docs?.length || 0} docs)</h2>
          {result?.selected_docs?.length ? (
            <ul className="doc-list">
              {result.selected_docs.map((doc) => (
                <li key={doc.doc_id} className="doc-item">
                  <div className="doc-meta">
                    <span className="doc-type">{doc.doc_type}</span>
                    <strong>{doc.doc_id}</strong>
                    <span className="muted">Score: {doc.relevance_score.toFixed(2)}</span>
                  </div>
                  <p className="muted">{doc.snippet}</p>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted">No documents selected yet.</p>
          )}
        </section>

        {/* 3. Show 3 Candidate Paths with NLI Score */}
        <section className="card">
          <h2>3. Candidate Reasoning Paths (NLI-Guided)</h2>
          <div className="paths-grid">
            {(result?.candidate_paths?.length
              ? result.candidate_paths
              : [1, 2, 3].map((id) => ({
                  path_id: id,
                  reasoning: "Waiting for reconciliation...",
                  nli_label: "NEUTRAL",
                  nli_score: 0.0,
                  is_selected: false,
                }))
            ).map((path) => (
              <div
                key={path.path_id}
                className={`path-card ${path.is_selected ? "path-selected" : ""}`}
              >
                <div className="path-header">
                  <span>Path #{path.path_id}</span>
                  <span className="badge">
                    {path.nli_label} ({path.nli_score.toFixed(2)})
                  </span>
                </div>
                <div className="score-bar-bg">
                  <div
                    className="score-bar-fill"
                    style={{ width: `${Math.round(path.nli_score * 100)}%` }}
                  />
                </div>
                <p className="muted">
                  {expandedPaths[path.path_id] || path.reasoning.length <= 160
                    ? path.reasoning
                    : `${path.reasoning.slice(0, 160)}...`}
                </p>
                {path.reasoning.length > 160 && (
                  <button
                    type="button"
                    className="show-more-btn"
                    onClick={() => toggleExpand(path.path_id)}
                  >
                    {expandedPaths[path.path_id] ? "Show Less" : "Show More"}
                  </button>
                )}
              </div>
            ))}
          </div>
        </section>

        {/* 4. Final Decision + Faithfulness Meter */}
        <section className="card">
          <h2>4. Final Decision</h2>
          <div className="decision-row">
            <span
              className={`decision-pill ${
                result?.decision === "AUTO-APPROVE"
                  ? "approve"
                  : result?.decision === "FLAG TO HUMAN"
                  ? "flag"
                  : "pending"
              }`}
            >
              {result?.decision || "PENDING"}
            </span>
            <div className="meter-wrap">
              <span>
                Faithfulness Meter: {Math.round((result?.faithfulness_score || 0) * 100)}%
              </span>
              <div className="meter-bar">
                <div
                  className="meter-fill"
                  style={{ width: `${Math.round((result?.faithfulness_score || 0) * 100)}%` }}
                />
              </div>
            </div>
          </div>
          {result?.reason && <p className="reason-box">{result.reason}</p>}
        </section>
      </main>
    </div>
  );
}
