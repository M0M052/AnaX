import unittest

from src.ingest_repo import clean_commit_message, dedupe, issue_to_text, thread_to_pairs


class TestIngestRepo(unittest.TestCase):
    def test_clean_commit_message(self):
        self.assertEqual(clean_commit_message("fix: null deref"), "fix: null deref")
        self.assertIsNone(clean_commit_message("Merge pull request #12"))
        self.assertIsNone(clean_commit_message("merge branch 'x'"))
        self.assertIsNone(clean_commit_message(""))
        self.assertIsNone(clean_commit_message("short"))
        self.assertEqual(len(clean_commit_message("a" * 300)), 280)

    def test_issue_to_text(self):
        self.assertEqual(issue_to_text("Bug in parser", "It crashes"), "Bug in parser\n\nIt crashes")
        self.assertEqual(issue_to_text("Title only", ""), "Title only")
        self.assertIsNone(issue_to_text("", ""))
        self.assertIsNone(issue_to_text("Hi", ""))
        self.assertEqual(len(issue_to_text("Title", "b" * 1000)), 500)

    def test_dedupe(self):
        self.assertEqual(dedupe(["a", "b", "a", "c", "b"]), ["a", "b", "c"])

    def test_thread_to_pairs(self):
        thread = {"title": "Bug in parser", "body": "It crashes"}
        comments = [
            {"body": "random comment", "association": "NONE"},
            {"body": "maintainer fix", "association": "MEMBER"},
        ]
        pairs = thread_to_pairs(thread, comments)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["prompt"], "Bug in parser\n\nIt crashes")
        self.assertEqual(pairs[0]["response"], "maintainer fix")
        self.assertEqual(pairs[1]["response"], "random comment")
        self.assertEqual(len(thread_to_pairs(thread, comments, max_pairs=1)), 1)
        self.assertEqual(thread_to_pairs({"title": "", "body": ""}, comments), [])


if __name__ == "__main__":
    unittest.main()
