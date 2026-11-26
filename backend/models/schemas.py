from typing import List, Literal, Optional
from pydantic import BaseModel


class InvoiceInput(BaseModel):
    invoice_id: str
    vendor: str
    po_number: Optional[str] = None
    total_amount: float
    currency: str = "USD"
    line_items: List[dict] = []


class SelectedDoc(BaseModel):
    doc_id: str
    doc_type: str
    cluster_id: int
    relevance_score: float
    snippet: str


class CandidatePath(BaseModel):
    path_id: int
    reasoning: str
    nli_label: Literal["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]
    nli_score: float
    is_selected: bool = False


class ReconciliationResponse(BaseModel):
    invoice_id: str
    selected_docs: List[SelectedDoc]
    candidate_paths: List[CandidatePath]
    decision: Literal["AUTO-APPROVE", "FLAG TO HUMAN"]
    faithfulness_score: float
    reason: str

