"""Local PDF question answering with LangChain, Chroma, and Gradio."""
import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
os.environ.setdefault('USE_TF', '0')

import gradio as gr
from chromadb import EphemeralClient
from chromadb.config import Settings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer


class LocalEmbeddings(Embeddings):
    """Fit the vocabulary on the uploaded PDF and use it for queries too."""

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=4096)
        self.vectorizer.fit(texts)

    def embed_documents(self, texts):
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def document_loader(file):
    return PyPDFLoader(str(file)).load()


def text_splitter(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
    return [doc for doc in splitter.split_documents(documents) if doc.page_content.strip()]


def vector_database(chunks, client, collection_name):
    embeddings = LocalEmbeddings([chunk.page_content for chunk in chunks])
    return Chroma.from_documents(chunks, embeddings, client=client,
                                 collection_name=collection_name,
                                 collection_metadata={"hnsw:space": "cosine"})


@lru_cache(maxsize=1)
def get_llm():
    """Load an extractive QA Transformer from disk when available."""
    import torch
    from transformers import pipeline

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = os.getenv("QA_MODEL")
    if not model or not Path(model).is_dir():
        raise RuntimeError("Set QA_MODEL to a local extractive QA model directory.")
    return pipeline("question-answering", model=model, tokenizer=model, device=-1,
                    framework="pt")


def answer_question(file, question):
    if not file or not question.strip():
        raise gr.Error("Upload a PDF and enter a question.")

    chunks = text_splitter(document_loader(file))
    if not chunks:
        raise gr.Error("This PDF has no selectable text. Try a text-based PDF.")

    client = EphemeralClient(Settings(anonymized_telemetry=False))
    collection_name = f"qa-{uuid4().hex}"
    try:
        store = vector_database(chunks, client, collection_name)
        retriever = store.as_retriever(search_kwargs={"k": min(4, len(chunks))})
        relevant = retriever.invoke(question)
        qa = get_llm()
        candidates = []
        for doc in relevant:
            result = qa(question=question, context=doc.page_content)
            candidates.append((result["score"], result["answer"], doc))
        score, answer, source = max(candidates, key=lambda item: item[0])
        if score < 0.12 or not answer.strip():
            return "I could not find a reliable answer in the PDF.", ""
        page = int(source.metadata.get("page", 0)) + 1
        excerpt = next((line.strip() for line in source.page_content.splitlines()
                        if answer in line), source.page_content[:300])
        return answer, f"{Path(file).name} · page {page}\n\n{excerpt}"
    finally:
        if collection_name in [getattr(c, "name", c) for c in client.list_collections()]:
            client.delete_collection(collection_name)


def build_interface():
    css = """
    .gradio-container { max-width: 980px !important; margin: auto !important; }
    #qa-title h1 { color: #263445; font-family: Georgia, serif; margin-bottom: .25em; }
    #qa-title { border-left: 4px solid #D4A017; padding-left: 16px; margin: 24px 0 16px; }
    """
    with gr.Blocks(title="PDF QA Bot", theme=gr.themes.Soft(primary_hue="amber"), css=css) as demo:
        gr.Markdown("# PDF QA Bot\nUpload a text-based PDF and ask a question. The bot finds a source passage and extracts an answer locally.",
                    elem_id="qa-title")
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="PDF document", file_types=[".pdf"], type="filepath")
                question = gr.Textbox(label="Question", placeholder="What would you like to know?")
                ask = gr.Button("Ask the PDF", variant="primary")
            with gr.Column():
                answer = gr.Textbox(label="Answer", interactive=False)
                source = gr.Textbox(label="Source excerpt", lines=5, interactive=False)
        ask.click(answer_question, [upload, question], [answer, source], api_name="ask_pdf")
        question.submit(answer_question, [upload, question], [answer, source], api_name=False)
    return demo


if __name__ == "__main__":
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    build_interface().launch(server_name="127.0.0.1", server_port=7860, share=False)


