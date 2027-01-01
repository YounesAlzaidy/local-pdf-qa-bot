import os
import unittest
from pathlib import Path
import app

PDF = Path(__file__).parent / "examples" / "library-guide.pdf"

class TestPdfQA(unittest.TestCase):
    def test_load_and_chunk(self):
        chunks = app.text_splitter(app.document_loader(PDF))
        self.assertTrue(any("8:00 p.m." in c.page_content for c in chunks))

    def test_embedding_dimensions(self):
        model = app.LocalEmbeddings(["library closes at eight", "books may be borrowed"])
        self.assertEqual(len(model.embed_query("library")), len(model.embed_documents(["books"])[0]))

    def test_missing_input(self):
        with self.assertRaises(Exception):
            app.answer_question(None, "")

    @unittest.skipUnless(os.getenv("QA_MODEL"), "QA_MODEL not set")
    def test_answer(self):
        answer, source = app.answer_question(str(PDF), "What time does the library close on weekdays?")
        self.assertIn("8:00", answer)
        self.assertIn("page 1", source.lower())
        self.assertIn("8:00", source)

if __name__ == "__main__":
    unittest.main()
