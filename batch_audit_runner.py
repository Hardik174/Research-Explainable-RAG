"""
batch_audit_runner.py

Batch runner for Explainable RAG system.
Reads queries from a text file, runs them through the existing pipeline,
and writes a self-auditing context log to a CSV file.

IMPORTANT:
- Fill QUERY_FILE and CSV_OUTPUT_FILE before running.
- This script does NOT change retrieval or generation logic.
"""
# ============================
# CONFIGURATION (FILL THESE)
# ============================

QUERY_FILE = "queries.txt"          # e.g. "queries.txt"
CSV_OUTPUT_FILE = "DataSiriAnalytic.csv"     # e.g. "audit_output.csv"

print("Batch audit started...")
print(f"Reading queries from: {QUERY_FILE}")


import csv
from typing import List, Dict

from chatbot import process_query
from embed_store import load_index_and_chunks





# ============================
# HELPER FUNCTIONS
# ============================

def read_queries(file_path: str) -> List[str]:
    """Read user queries from a text file (one query per line)."""
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_context_audit_log(
    used_docs: List[str],
    excluded_docs: List[str],
    avg_similarity: float,
    confidence: str
) -> str:
    """
    Convert internal decisions into a human-readable audit log.
    """
    log_parts = []

    if used_docs:
        log_parts.append(
            f"Selected documents {', '.join(used_docs)} due to highest relevance scores."
        )

    if excluded_docs:
        log_parts.append(
            f"Excluded documents {', '.join(excluded_docs)} due to low similarity."
        )

    log_parts.append(f"Average similarity score: {avg_similarity:.2f}.")
    log_parts.append(f"Overall confidence level: {confidence}.")

    return " ".join(log_parts)


# ============================
# MAIN EXECUTION
# ============================

def run_batch_audit():
    print("Loading FAISS index, chunks, and metadata...")
    index, chunks, metadata = load_index_and_chunks()

    print("Reading queries...")
    queries = read_queries(QUERY_FILE)

    all_documents = sorted(set(meta.get("source", "unknown") for meta in metadata))

    fieldnames = [
        "query",
        "final_answer",
        "used_documents",
        "excluded_documents",
        "avg_similarity",
        "confidence",
        "context_audit_log",
        "used_sections",
        "citation_count"
    ]
    
    # Write header initially
    with open(CSV_OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

    for query in queries:
        print(f"\nProcessing query: {query}")

        # Need to pass all required args to process_query which is imported from chatbot
        # but batck_audit seems to be missing them. Let's assume it initializes everything or 
        # mock them? Wait, batch_audit_runner doesn't initialize nlp. Let's fix process_query call:
        from chatbot import initialize_spacy
        nlp = initialize_spacy()
        
        result = process_query(query, index, chunks, metadata, nlp, is_research_mode=True)

        final_answer = result["answer"]
        used_source = result["source"]
        confidence = result["confidence"]
        avg_similarity = result.get("avg_similarity", 0.0)
        citations = result.get("citations", [])
        used_sections_list = result.get("used_sections", [])

        used_documents = []
        excluded_documents = []

        if used_source != "unknown":
            used_documents = [used_source]
            excluded_documents = [
                doc for doc in all_documents if doc != used_source
            ]
        else:
            excluded_documents = all_documents

        audit_log = build_context_audit_log(
            used_docs=used_documents,
            excluded_docs=excluded_documents,
            avg_similarity=avg_similarity,
            confidence=confidence
        )

        row_data = {
            "query": query,
            "final_answer": final_answer,
            "used_documents": ", ".join(used_documents) if used_documents else "None",
            "excluded_documents": ", ".join(excluded_documents) if excluded_documents else "None",
            "avg_similarity": f"{avg_similarity:.2f}",
            "confidence": confidence,
            "context_audit_log": audit_log,
            "used_sections": ", ".join(used_sections_list) if used_sections_list else "None",
            "citation_count": len(citations)
        }
        
        # Append to CSV immediately
        with open(CSV_OUTPUT_FILE, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writerow(row_data)

    print("\nBatch audit completed successfully.")

    print("Batch audit completed successfully.")


if __name__ == "__main__":
    run_batch_audit()
