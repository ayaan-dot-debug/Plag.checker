import os
import sqlite3
from datetime import datetime
from typing import List, Dict, Any
import threading
import uuid

from flask import Flask, render_template, request, jsonify

from services.db import ensure_db_initialized, insert_document_if_not_exists, fetch_all_documents
from services.extract import extract_text_from_upload
from services.scrape import fetch_online_sources_text
from services.nlp import analyze_similarity

# Simple in-memory job store (for demo only)
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def create_app() -> Flask:
    app = Flask(__name__)

    # Ensure database exists and is seeded
    ensure_db_initialized()

    @app.route("/")
    def index():
        return render_template("index.html")

    def _run_job(job_id: str, text_to_check: str, options: Dict[str, Any]) -> None:
        def progress(pct: int, msg: str) -> None:
            with JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is not None:
                    job["progress"] = pct
                    job["status"] = msg
        try:
            progress(1, "Starting")
            db_docs = fetch_all_documents(limit=50)
            online_sources = []
            if not options.get("fast", False):
                progress(10, "Fetching online sources")
                online_sources = fetch_online_sources_text(text_to_check, max_sources=3, timeout_secs=6)
            else:
                progress(10, "Fast mode: skipping web sources")

            result = analyze_similarity(
                query_text=text_to_check,
                db_documents=db_docs,
                online_documents=online_sources,
                use_hf=(options.get("use_hf", False) and not options.get("fast", False)),
                threshold_percent=options.get("threshold", 80.0),
                ignore_options=options.get("ignore_options", {}),
                progress_callback=progress,
            )
            with JOBS_LOCK:
                JOBS[job_id]["result"] = result
                JOBS[job_id]["done"] = True
                JOBS[job_id]["progress"] = 100
                JOBS[job_id]["status"] = "Done"
        except Exception as exc:
            with JOBS_LOCK:
                JOBS[job_id]["error"] = str(exc)
                JOBS[job_id]["done"] = True
                JOBS[job_id]["progress"] = 100
                JOBS[job_id]["status"] = "Error"

    @app.post("/api/start_check")
    def api_start_check():
        try:
            input_text = request.form.get("text", "").strip()
            use_hf = request.form.get("use_hf", "false").lower() == "true"
            fast_mode = request.form.get("fast", "false").lower() == "true"
            try:
                threshold = float(request.form.get("threshold", "80"))
            except Exception:
                threshold = 80.0
            ignore_quotes = request.form.get("ignore_quotes", "false").lower() == "true"
            ignore_bibliography = request.form.get("ignore_bibliography", "false").lower() == "true"
            ignore_common = request.form.get("ignore_common", "false").lower() == "true"

            uploaded_file_text = ""
            if "file" in request.files and request.files["file"] and request.files["file"].filename:
                uploaded_file_text = extract_text_from_upload(request.files["file"]) or ""

            text_to_check = input_text or uploaded_file_text
            if not text_to_check:
                return jsonify({"error": "Please provide text or upload a file."}), 400

            if input_text:
                insert_document_if_not_exists(title=f"User Submission {datetime.utcnow().isoformat()}", content=input_text, source="user")

            job_id = uuid.uuid4().hex
            with JOBS_LOCK:
                JOBS[job_id] = {"progress": 1, "status": "Queued", "done": False}

            options = {
                "use_hf": use_hf,
                "fast": fast_mode,
                "threshold": threshold,
                "ignore_options": {
                    "quotes": ignore_quotes,
                    "bibliography": ignore_bibliography,
                    "common": ignore_common,
                },
            }

            t = threading.Thread(target=_run_job, args=(job_id, text_to_check, options), daemon=True)
            t.start()

            return jsonify({"job_id": job_id})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/progress/<job_id>")
    def api_progress(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return jsonify({"error": "Job not found"}), 404
            return jsonify({"progress": job.get("progress", 0), "status": job.get("status", ""), "done": job.get("done", False), "has_result": "result" in job, "error": job.get("error")})

    @app.get("/api/result/<job_id>")
    def api_result(job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job is None:
                return jsonify({"error": "Job not found"}), 404
            if not job.get("done"):
                return jsonify({"error": "Job not finished"}), 202
            if job.get("error"):
                return jsonify({"error": job.get("error")}), 500
            return jsonify(job.get("result"))

    # Keep sync endpoint for compatibility
    @app.post("/api/check")
    def api_check():
        try:
            input_text = request.form.get("text", "").strip()
            use_hf = request.form.get("use_hf", "false").lower() == "true"
            try:
                threshold = float(request.form.get("threshold", "80"))
            except Exception:
                threshold = 80.0
            ignore_quotes = request.form.get("ignore_quotes", "false").lower() == "true"
            ignore_bibliography = request.form.get("ignore_bibliography", "false").lower() == "true"
            ignore_common = request.form.get("ignore_common", "false").lower() == "true"

            uploaded_file_text = ""
            if "file" in request.files and request.files["file"] and request.files["file"].filename:
                uploaded_file_text = extract_text_from_upload(request.files["file"]) or ""

            text_to_check = input_text or uploaded_file_text
            if not text_to_check:
                return jsonify({"error": "Please provide text or upload a file."}), 400

            if input_text:
                insert_document_if_not_exists(title=f"User Submission {datetime.utcnow().isoformat()}", content=input_text, source="user")

            db_docs = fetch_all_documents(limit=50)
            online_sources = fetch_online_sources_text(text_to_check, max_sources=3, timeout_secs=8)

            result = analyze_similarity(
                query_text=text_to_check,
                db_documents=db_docs,
                online_documents=online_sources,
                use_hf=use_hf,
                threshold_percent=threshold,
                ignore_options={
                    "quotes": ignore_quotes,
                    "bibliography": ignore_bibliography,
                    "common": ignore_common,
                },
            )

            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)


