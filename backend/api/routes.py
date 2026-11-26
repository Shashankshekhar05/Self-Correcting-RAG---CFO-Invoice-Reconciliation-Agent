from fastapi import APIRouter
from backend.models.schemas import InvoiceInput, ReconciliationResponse
from backend.services.rag_pipeline import run_reconciliation_pipeline

router = APIRouter()


@router.post("/reconcile", response_model=ReconciliationResponse)
def reconcile_invoice(invoice: InvoiceInput):
    """Reconcile an incoming invoice using Self-Correcting RAG."""
    return run_reconciliation_pipeline(invoice)

