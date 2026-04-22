# evaluate.py
from datasets import load_dataset
from naive_rag import run_naive_pipeline
from script_opt_ollama import chat_complete, retrieve, TOP_K, EMBED_MODEL_NAME
import pdfplumber
import time
import json
import csv
import os
from datetime import datetime

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        CONFIGURATION  (edit freely)                        ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  PDF_PATHS      – paths to the three PDF papers you want to evaluate on.   ║
# ║  DATASET_INDICES– QASper validation-split indices whose QA pairs match     ║
# ║                   each PDF above (must be the same order).                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

PDF_PATHS = [
    "pdfs/qasper_paper_1.pdf",   # ← third  paper
    "pdfs/qasper_paper_2.pdf",   # ← third  paper
    "pdfs/qasper_paper_3.pdf",   # ← third  paper
    "pdfs/qasper_paper_4.pdf",   # ← third  paper
    "pdfs/qasper_paper_5.pdf",   # ← third  paper

]

DATASET_INDICES = [0, 1, 2, 3, 4]   # QASper indices that match the PDFs above (same order)

# ─────────────────────────────────────────────────────────────────────────────


# ── Logging setup ─────────────────────────────────────────────────────────────
LOG_DIR       = "eval_logs"
os.makedirs(LOG_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
JSON_LOG_PATH = os.path.join(LOG_DIR, f"naive_rag_{RUN_TIMESTAMP}.json")
CSV_LOG_PATH  = os.path.join(LOG_DIR, f"naive_rag_{RUN_TIMESTAMP}.csv")

CSV_FIELDS = [
    "pdf_path", "paper_title",
    "question_index", "question", "ground_truth",
    "rag_answer", "elapsed_seconds", "retrieval_score", "generation_score", "embedding_model",
]

def init_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

def append_csv_row(path, row: dict):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)

def save_json_log(path, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def extract_pdf_text(pdf_path: str) -> str:
    """Return all text from a PDF file as a single string."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as e:
        print(f"!!!!! Could not read {pdf_path}: {e}")
        return ""
# ─────────────────────────────────────────────────────────────────────────────


def judge_answer(question, ground_truth, rag_answer):
    """Uses the LLM to score the RAG answer from 0 to 10."""
    prompt = f"""
    You are an expert academic evaluator. 
    Question: {question}
    Ground Truth Answer: {ground_truth}
    RAG System Answer: {rag_answer}
    
    Did the RAG system correctly identify the core facts from the Ground Truth? 
    It is okay if the RAG system is more verbose, as long as it contains the facts.
    If the Ground Truth says "BIBREF19", and the RAG says "The text doesn't mention it", the score is 0.
    
    Score the RAG answer from 0 to 10 based on accuracy.
    Return ONLY an integer number between 0 and 10. No other text.
    """
    messages = [{"role": "user", "content": prompt}]
    response, _ = chat_complete(messages)
    try:
        score = int(''.join(filter(str.isdigit, response)))
        return score / 10.0
    except:
        return 0.0


def judge_retrieval(question, ground_truth, retrieved_chunks):
    """Evaluates Context Recall: did retrieval fetch enough evidence?"""
    safe_chunks = [str(chunk) for chunk in retrieved_chunks]
    combined_chunks = "\n---\n".join(safe_chunks)

    prompt = f"""
    You are an expert academic evaluator.
    Question: {question}
    Ground Truth Answer: {ground_truth}

    Retrieved Context from Database:
    {combined_chunks}

    Does the Retrieved Context contain the necessary facts to deduce the Ground Truth Answer?
    Score from 0 to 10. If the context is completely irrelevant or missing the facts, score 0.
    Return ONLY an integer number between 0 and 10. No other text.
    """
    messages = [{"role": "user", "content": prompt}]
    response, _ = chat_complete(messages)
    try:
        score = int(''.join(filter(str.isdigit, response)))
        return score / 10.0
    except:
        return 0.0


# ── Main evaluation ───────────────────────────────────────────────────────────
print("Loading QASper dataset...")
dataset = load_dataset("allenai/qasper", split="validation", trust_remote_code=True)

print(f"📁 Logging results to: {LOG_DIR}/")
init_csv(CSV_LOG_PATH)

global_total_score = 0
global_generation_score = 0
global_retrieval_score = 0
global_question_count = 0
full_log = {
    "run_timestamp": RUN_TIMESTAMP,
    "papers": [],
}

for pdf_path, ds_idx in zip(PDF_PATHS, DATASET_INDICES):

    item         = dataset[ds_idx]
    paper_title  = item["title"]
    questions    = item["qas"]["question"]
    answers_data = item["qas"]["answers"]

    print(f"\n{'='*60}")
    print(f"📄 PDF        : {pdf_path}")
    print(f"📄 Paper title: {paper_title}")
    print(f"{'='*60}")

    embedding_model = EMBED_MODEL_NAME

    paper_total_score = 0
    paper_generation_score = 0
    paper_retrieval_score = 0
    paper_records = []

    for i in range(len(questions)):
        query = questions[i]

        ground_truth = "Unknown"
        if answers_data[i] and answers_data[i]["answer"]:
            ans_dict = answers_data[i]["answer"][0]
            if ans_dict.get("free_form_answer"):
                ground_truth = ans_dict["free_form_answer"]
            elif ans_dict.get("extractive_spans"):
                ground_truth = ", ".join(ans_dict["extractive_spans"])
            elif ans_dict.get("yes_no") is not None:
                ground_truth = str(ans_dict["yes_no"])

        print(f"\n📝 Question {i+1}: {query}")
        print(f"✅ Ground Truth: {ground_truth}")

        start_time = time.time()
        state      = run_naive_pipeline(
            query,
            retrieve_fn=retrieve,
            chat_fn=chat_complete,
            top_k=TOP_K,
        )
        elapsed    = time.time() - start_time

        print(f"🤖 RAG Answer ({elapsed:.2f}s): {state['answer']}")

        retrieval_score = judge_retrieval(query, ground_truth, state["chunks"])
        paper_retrieval_score += retrieval_score
        print(f"🔎 Context Recall (LanceDB Score): {retrieval_score} / 1.0")

        generation_score = judge_answer(query, ground_truth, state["answer"])
        paper_generation_score += generation_score
        paper_total_score += generation_score
        print(f"⚖️  Answer Correctness Score: {generation_score} / 1.0")
        print("-" * 50)

        # ── Log record for this question ──────────────────────────────────
        record = {
            "pdf_path":        pdf_path,
            "paper_title":     paper_title,
            "question_index":  i + 1,
            "question":        query,
            "ground_truth":    ground_truth,
            "rag_answer":      state["answer"],
            "elapsed_seconds": round(elapsed, 2),
            "retrieval_score": retrieval_score,
            "generation_score": generation_score,
            "embedding_model": embedding_model,
        }
        paper_records.append(record)
        append_csv_row(CSV_LOG_PATH, record)
        # ─────────────────────────────────────────────────────────────────

    # ── Per-paper summary ─────────────────────────────────────────────────
    n = len(questions) if questions else 1
    avg_total = paper_total_score / n
    avg_generation = paper_generation_score / n
    avg_retrieval = paper_retrieval_score / n
    print(f"\n📊 [{paper_title}]")
    print(f"   Average Total Score:      {avg_total:.2f} / 1.0")
    print(f"   Average Generation Score: {avg_generation:.2f} / 1.0")
    print(f"   Average Retrieval Score:  {avg_retrieval:.2f} / 1.0")

    global_total_score += paper_total_score
    global_generation_score += paper_generation_score
    global_retrieval_score += paper_retrieval_score
    global_question_count += len(questions)

    full_log["papers"].append({
        "pdf_path":        pdf_path,
        "paper_title":     paper_title,
        "dataset_index":   ds_idx,
        "avg_total_score": round(avg_total, 2),
        "avg_generation_score": round(avg_generation, 2),
        "avg_retrieval_score": round(avg_retrieval, 2),
        "total_questions": len(questions),
        "results":         paper_records,
    })
    save_json_log(JSON_LOG_PATH, full_log)   # checkpoint after each paper

# ── Global summary ────────────────────────────────────────────────────────────
denom = global_question_count if global_question_count else 1
global_avg = global_total_score / denom
global_avg_generation = global_generation_score / denom
global_avg_retrieval = global_retrieval_score / denom
print(f"\n🏆 Overall Average Score            : {global_avg:.2f} / 1.0")
print(f"🏆 Overall Average Generation Score : {global_avg_generation:.2f} / 1.0")
print(f"🏆 Overall Average Retrieval Score  : {global_avg_retrieval:.2f} / 1.0")

full_log["summary"] = {
    "avg_total_score": round(global_avg, 2),
    "avg_generation_score": round(global_avg_generation, 2),
    "avg_retrieval_score": round(global_avg_retrieval, 2),
    "total_questions": global_question_count,
    "total_papers":    len(PDF_PATHS),
}
save_json_log(JSON_LOG_PATH, full_log)

print(f"\n📁 Full log saved → {JSON_LOG_PATH}")
print(f"📁 CSV  log saved → {CSV_LOG_PATH}")
