"""25 sample PDFs banata hai (2 workspaces) — 'Done when: 20+ documents' test ke liye.

python scripts/generate_sample_pdfs.py  ->  data/sample_pdfs/<workspace>/*.pdf
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_pdfs"

TOPICS = {
    "engineering": [
        ("FastAPI", "FastAPI is a Python web framework built on Starlette and Pydantic. It uses type hints to validate requests and automatically generates OpenAPI documentation at /docs. Async endpoints let one worker serve many concurrent I/O-bound requests."),
        ("Milvus", "Milvus is an open-source vector database. Milvus Lite runs embedded in a Python process and stores data in a local file, which makes it ideal for prototyping. Collections hold vectors plus scalar fields, and a partition key routes rows by tenant."),
        ("Embeddings", "An embedding model maps text to a dense vector so that semantically similar texts are close under cosine similarity. BGE-small produces 384-dimensional vectors. Queries and documents must be embedded with the same model."),
        ("Chunking", "Chunking splits long documents into overlapping pieces. Typical sizes are 500 to 1000 characters with 10 to 20 percent overlap. Splitting at sentence boundaries keeps chunks coherent and improves retrieval quality."),
        ("Server-Sent Events", "Server-Sent Events (SSE) is a one-way streaming protocol over HTTP. The server sends lines of the form 'event:' and 'data:' separated by a blank line. Browsers consume it with EventSource. It is simpler than WebSockets for token streaming."),
        ("Background jobs", "Long-running work such as document ingestion should run outside the request. The API returns 202 Accepted with a job id, and clients poll a status endpoint. A bounded worker pool provides backpressure so the server is not overloaded."),
        ("Pydantic", "Pydantic validates data using Python type annotations. In FastAPI, request bodies declared as Pydantic models are parsed and validated automatically; invalid input yields a 422 response with error details."),
        ("Retrieval", "Retrieval-augmented generation retrieves the top-k most similar chunks for a question and passes them to the language model as context. The model is instructed to answer only from the context and cite its sources."),
        ("Multi-tenancy", "In a multi-tenant RAG system every chunk carries a workspace_id. Every search applies a filter on workspace_id so one tenant can never retrieve another tenant's documents. Partition keys make these filtered searches efficient."),
        ("Async Python", "asyncio runs coroutines on a single-threaded event loop. CPU-bound or blocking calls must be moved off the loop with asyncio.to_thread, otherwise every other request stalls while they run."),
        ("Docker", "Docker packages an application with its dependencies into an image. A docker-compose file can run the API next to a standalone Milvus server, etcd and MinIO for a production-like local setup."),
        ("Observability", "Production RAG services log retrieval scores, latency per stage, and token usage. Tracing each request from upload to answer makes it easy to find whether quality problems come from chunking, retrieval or generation."),
        ("Evaluation", "RAG evaluation measures retrieval recall at k and answer faithfulness. A small golden set of questions with known source pages is enough to catch regressions when chunk size or the embedding model changes."),
    ],
    "hr": [
        ("Leave policy", "Employees receive 24 days of paid annual leave per calendar year. Up to 5 unused days can be carried over to the next year. Leave requests must be submitted at least two weeks in advance through the HR portal."),
        ("Remote work", "Employees may work remotely up to three days per week with manager approval. Core collaboration hours are 11 AM to 4 PM local time. A home office stipend of 500 dollars is provided once per year."),
        ("Health insurance", "The company health plan covers the employee, spouse and up to two children. Annual coverage is up to 5 lakh rupees per family. Claims are filed online and reimbursed within 15 working days."),
        ("Onboarding", "New hires complete onboarding in their first two weeks. Day one covers laptop setup and security training. Each new hire is assigned a buddy who helps them navigate teams, tools and culture."),
        ("Performance reviews", "Performance reviews happen twice a year, in April and October. Ratings use a five-point scale. Promotions are decided in the October cycle based on impact, ownership and peer feedback."),
        ("Travel policy", "Business travel must be pre-approved. Economy class is standard for flights under six hours. The daily meal allowance is 60 dollars, and receipts must be submitted within 30 days of return."),
        ("Code of conduct", "All employees must treat colleagues with respect. Harassment and discrimination are not tolerated. Concerns can be raised anonymously through the ethics hotline, and retaliation against reporters is prohibited."),
        ("Learning budget", "Each employee has an annual learning budget of 1000 dollars for courses, books and conferences. Unused budget does not carry over. Requests are approved by the direct manager."),
        ("Parental leave", "Primary caregivers receive 26 weeks of paid parental leave and secondary caregivers receive 6 weeks. Leave can be taken any time within the first year after birth or adoption."),
        ("Resignation", "Employees resigning must serve a notice period of 60 days. Unused annual leave may be adjusted against the notice period. Final settlement is processed within 45 days of the last working day."),
        ("Holidays", "The company observes 12 public holidays per year, published in December for the following year. Employees may swap up to two holidays for regional festivals of their choice."),
        ("IT security", "Laptops must use full-disk encryption and auto-lock after five minutes. Passwords must be at least 14 characters and multi-factor authentication is mandatory for all company accounts."),
    ],
}


def make_pdf(path: Path, title: str, body: str) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    # 2 pages: body + thoda extra filler taaki multi-page/multi-chunk path bhi test ho
    for _ in range(3):
        story += [Paragraph(body, styles["BodyText"]), Spacer(1, 8)]
    story.append(PageBreak())
    story.append(Paragraph(f"{title} — summary", styles["Heading2"]))
    story.append(Paragraph(f"Summary of {title}: {body.split('.')[0]}.", styles["BodyText"]))
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def main() -> None:
    n = 0
    for ws, items in TOPICS.items():
        d = OUT / ws
        d.mkdir(parents=True, exist_ok=True)
        for title, body in items:
            make_pdf(d / f"{title.lower().replace(' ', '_')}.pdf", title, body)
            n += 1
    print(f"Created {n} PDFs in {OUT}")


if __name__ == "__main__":
    main()
