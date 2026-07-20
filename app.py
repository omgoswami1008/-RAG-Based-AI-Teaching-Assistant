import os
import shutil
from flask import Flask, render_template, request, jsonify, session
from document_processor import load_documents, split_documents
from vector_store import create_vector_store, load_vector_store
from rag_pipeline import get_qa_chain, ask_question

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = "uploaded_docs"
VECTOR_STORE_PATH = "vector_store"
ALLOWED_EXTENSIONS = {"pdf", "txt", "docx", "csv", "pptx"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

qa_chain = None
conversation_history = []


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_file_stats():
    files = []
    if os.path.exists(UPLOAD_FOLDER):
        for f in os.listdir(UPLOAD_FOLDER):
            filepath = os.path.join(UPLOAD_FOLDER, f)
            size = os.path.getsize(filepath)
            if size > 1024 * 1024:
                size_str = f"{size / (1024 * 1024):.1f} MB"
            elif size > 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size} B"
            files.append({"name": f, "size": size_str})
    return files


@app.route("/")
def index():
    files = get_file_stats()
    has_docs = len(files) > 0
    return render_template("index.html", files=files, has_docs=has_docs)


@app.route("/upload", methods=["POST"])
def upload():
    if "files" not in request.files:
        return jsonify({"error": "No files selected"}), 400

    files = request.files.getlist("files")
    uploaded = 0

    for file in files:
        if file and file.filename and allowed_file(file.filename):
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            uploaded += 1

    if uploaded == 0:
        return jsonify({"error": "No valid files uploaded. Supported: PDF, TXT, DOCX, CSV, PPTX."}), 400

    documents = load_documents(UPLOAD_FOLDER)
    if not documents:
        return jsonify({"error": "Could not extract text from uploaded files."}), 400

    chunks = split_documents(documents)
    create_vector_store(chunks, VECTOR_STORE_PATH)

    global qa_chain
    vectorstore = load_vector_store(VECTOR_STORE_PATH)
    qa_chain = get_qa_chain(vectorstore)

    return jsonify({
        "message": f"Uploaded {uploaded} file(s). Processed {len(chunks)} text chunks. Ready to chat!",
        "files": get_file_stats(),
        "chunks": len(chunks)
    })


@app.route("/ask", methods=["POST"])
def ask():
    global qa_chain, conversation_history

    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    if qa_chain is None:
        vectorstore = load_vector_store(VECTOR_STORE_PATH)
        if vectorstore is None:
            return jsonify({"error": "No documents uploaded yet. Please upload files first."}), 400
        qa_chain = get_qa_chain(vectorstore)

    result = ask_question(qa_chain, question)

    conversation_history.append({"role": "user", "content": question})
    conversation_history.append({
        "role": "bot",
        "content": result["answer"],
        "sources": result.get("sources", []),
        "pages": result.get("pages", [])
    })

    return jsonify(result)


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = data.get("query", "").strip()

    if not query:
        return jsonify({"error": "Please enter a search query."}), 400

    vectorstore = load_vector_store(VECTOR_STORE_PATH)
    if vectorstore is None:
        return jsonify({"error": "No documents uploaded yet."}), 400

    results = vectorstore.similarity_search_with_score(query, k=5)
    formatted = []
    for doc, score in results:
        formatted.append({
            "content": doc.page_content[:500],
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page", "?"),
            "relevance_score": round(float(score), 4)
        })

    return jsonify({"results": formatted, "total": len(formatted)})


@app.route("/history", methods=["GET"])
def history():
    return jsonify({"history": conversation_history[-20:]})


@app.route("/clear-history", methods=["POST"])
def clear_history():
    global conversation_history
    conversation_history = []
    return jsonify({"message": "Conversation history cleared."})


@app.route("/delete/<filename>", methods=["POST"])
def delete_file(filename):
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if os.path.exists(filepath):
        os.remove(filepath)

    global qa_chain, conversation_history
    qa_chain = None
    conversation_history = []

    if os.path.exists(VECTOR_STORE_PATH):
        shutil.rmtree(VECTOR_STORE_PATH)

    remaining = load_documents(UPLOAD_FOLDER) if os.listdir(UPLOAD_FOLDER) else []
    if remaining:
        chunks = split_documents(remaining)
        create_vector_store(chunks, VECTOR_STORE_PATH)
        vectorstore = load_vector_store(VECTOR_STORE_PATH)
        qa_chain = get_qa_chain(vectorstore)

    return jsonify({
        "message": f"Deleted {filename}. Knowledge base rebuilt.",
        "files": get_file_stats()
    })


if __name__ == "__main__":
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    app.run(debug=True, port=5000)
