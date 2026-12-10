from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from verify_public_tree import verify


class PublicTreeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        run(["git", "init", "--quiet", self.root], check=True)
        (self.root / ".gitignore").write_text("private/\n*.zip\n", encoding="utf-8")
        (self.root / "README.md").write_text("Public fixture\n", encoding="utf-8")
        self.git("add", ".gitignore", "README.md")

    def git(self, *args):
        return run(["git", "-C", self.root, *args], check=True, capture_output=True)

    def test_accepts_public_tracked_files(self):
        verify(self.root)

    def test_rejects_an_ignored_file_that_was_force_added(self):
        private = self.root / "private/notes.md"
        private.parent.mkdir()
        private.write_text("Internal fixture\n", encoding="utf-8")
        self.git("add", "--force", "private/notes.md")
        with self.assertRaisesRegex(ValueError, "Ignored paths are already tracked"):
            verify(self.root)

    def test_rejects_personal_email_and_private_key_material(self):
        path = self.root / "notes.txt"
        email = "fixture.user@" + "gmail.com"
        key_header = "-----BEGIN " + "PRIVATE KEY-----"
        path.write_text(f"{email}\n{key_header}\n", encoding="utf-8")
        self.git("add", "notes.txt")
        with self.assertRaisesRegex(ValueError, "personal email address"):
            verify(self.root)

    def test_scans_the_index_instead_of_mutable_working_tree_bytes(self):
        path = self.root / "notes.txt"
        email = "staged.fixture@" + "outlook.com"
        path.write_text(email + "\n", encoding="utf-8")
        self.git("add", "notes.txt")
        path.write_text("Sanitized working copy\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "personal email address"):
            verify(self.root)

    def test_scans_tracked_content_even_when_working_file_is_missing(self):
        path = self.root / "notes.txt"
        key_header = "-----BEGIN " + "PRIVATE KEY-----"
        path.write_text(key_header + "\n", encoding="utf-8")
        self.git("add", "notes.txt")
        path.unlink()
        with self.assertRaisesRegex(ValueError, "private key"):
            verify(self.root)

    def test_rejects_a_github_token(self):
        path = self.root / "credentials.txt"
        token = "gh" + "p_" + "A" * 36
        path.write_text(token + "\n", encoding="utf-8")
        self.git("add", "credentials.txt")
        with self.assertRaisesRegex(ValueError, "GitHub token"):
            verify(self.root)

    def test_rejects_a_cloud_access_key(self):
        path = self.root / "credentials.txt"
        access_key = "AK" + "IA" + "A" * 16
        path.write_text(access_key + "\n", encoding="utf-8")
        self.git("add", "credentials.txt")
        with self.assertRaisesRegex(ValueError, "cloud access key"):
            verify(self.root)

    def test_rejects_a_google_api_key(self):
        path = self.root / "credentials.txt"
        api_key = "AI" + "za" + "A" * 35
        path.write_text(api_key + "\n", encoding="utf-8")
        self.git("add", "credentials.txt")
        with self.assertRaisesRegex(ValueError, "Google API key"):
            verify(self.root)

    def test_rejects_unscanned_large_files(self):
        path = self.root / "large.bin"
        path.write_bytes(b"A" * 11)
        self.git("add", "large.bin")
        with patch("verify_public_tree.MAX_SCAN_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "exceed the privacy scan limit"):
                verify(self.root)


if __name__ == "__main__":
    unittest.main()
