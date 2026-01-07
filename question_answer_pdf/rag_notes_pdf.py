# ------------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ------------------------------------------------------
# gradio -> for web UI design
# faiss -> for vector search
# numpy -> for numerical vector operations
# PdfReader -> to read & extract text from PDF
# SentenceTransformer -> to convert text into embeddings
# pipeline -> Hugging Face QA model for answers
# ------------------------------------------------------
import gradio as gr
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# ------------------------------------------------------
# LOAD EMBEDDING MODEL
# ------------------------------------------------------
# "all-MiniLM-L6-v2" is a fast small Transformer model
# It converts sentences into vector embeddings
# These vectors help FAISS search similar text
# ------------------------------------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ------------------------------------------------------
# LOAD QUESTION-ANSWERING MODEL
# ------------------------------------------------------
# HuggingFace "roberta-base-squad2" answers questions
# It needs:
#   - user question
#   - PDF paragraph context
# ------------------------------------------------------
qa_model = pipeline(
    "question-answering",
    model="deepset/roberta-base-squad2",
    tokenizer="deepset/roberta-base-squad2"
)


# ------------------------------------------------------
# GLOBAL VARIABLES
# ------------------------------------------------------
# documents -> stores text paragraphs from PDF
# embeddings -> stores vector representation
# index -> FAISS search index
# ------------------------------------------------------
documents = []
embeddings = None
index = None


# ------------------------------------------------------
# FUNCTION: LOAD PDF + BUILD VECTOR DATABASE
# ------------------------------------------------------
def load_pdf(file):
    global documents, embeddings, index

    # STEP 1: READ PDF FILE
    reader = PdfReader(file.name)

    # STEP 2: EXTRACT TEXT FROM ALL PAGES
    full_text = ""
    for page in reader.pages:
        full_text += page.extract_text() + "\n"

    # STEP 3: SPLIT PDF TEXT INTO LINES
    # each line becomes a searchable document
    documents = full_text.split("\n")

    # STEP 4: CONVERT TEXT INTO VECTOR EMBEDDINGS
    vectors = embedder.encode(documents)

    # STEP 5: CONVERT TO NUMPY FLOAT FORMAT
    vectors = np.array(vectors, dtype="float32")

    # STEP 6: SAVE EMBEDDINGS
    embeddings = vectors

    # STEP 7: CREATE FAISS VECTOR INDEX
    index = faiss.IndexFlatL2(vectors.shape[1])

    # STEP 8: ADD VECTORS TO INDEX
    index.add(vectors)

    # CONFIRMATION MESSAGE
    return "PDF uploaded and indexed successfully! You can now ask questions."


# ------------------------------------------------------
# FUNCTION: ANSWER USER QUESTION
# ------------------------------------------------------
def ask_question(query):
    global documents, embeddings, index

    # check if PDF is loaded
    if index is None:
        return "❗Please upload PDF first."

    # STEP 1: EMBED USER QUESTION
    q_vector = embedder.encode([query])

    # STEP 2: CONVERT TO NUMPY FORMAT
    q_vector = np.array(q_vector, dtype="float32")

    # STEP 3: SEARCH BEST MATCHING TEXT IN PDF
    distances, positions = index.search(q_vector, k=3)

    # STEP 4: GET TOP MATCHING PARAGRAPHS
    context = "\n".join([documents[i] for i in positions[0]])

    # STEP 5: RUN QA MODEL TO FORM ANSWER
    result = qa_model({
        "question": query,
        "context": context
    })

    # RETURN ANSWER + CONTEXT
    return f"💡 Answer: {result['answer']}\n\n📌 Context:\n{context}"


# ------------------------------------------------------
# BUILD GRADIO UI
# ------------------------------------------------------
with gr.Blocks() as interface:

    # TITLE + DESCRIPTION
    gr.Markdown("# 📘 Smart Notes PDF Q&A (RAG Engine)")
    gr.Markdown("Upload any PDF, then ask questions from your notes.")

    # FILE UPLOAD SECTION
    pdf_file = gr.File(label="📂 Upload Notes PDF")
    upload_btn = gr.Button("Process PDF")
    upload_output = gr.Textbox(label="Status")

    # QUESTION INPUT + OUTPUT
    question = gr.Textbox(label="Ask Question")
    answer = gr.Textbox(label="Answer Output")
    ask_btn = gr.Button("Ask")

    # ON CLICK -> RUN FUNCTIONS
    upload_btn.click(load_pdf, inputs=pdf_file, outputs=upload_output)
    ask_btn.click(ask_question, inputs=question, outputs=answer)


# ------------------------------------------------------
# START APPLICATION
# ------------------------------------------------------
interface.launch()
