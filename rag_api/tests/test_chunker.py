from app.ingestion.chunker import chunk_pages
from app.ingestion.parser import Page


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_pages([Page(1, text)], chunk_size=300, overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    # overlap: agle chunk ki shuruaat pichle chunk ke end mein milni chahiye
    assert chunks[1].text[:20] in chunks[0].text
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_page_numbers_tracked():
    chunks = chunk_pages([Page(1, "a " * 10), Page(3, "b " * 10)], 100, 10)
    assert [c.page for c in chunks] == [1, 3]
