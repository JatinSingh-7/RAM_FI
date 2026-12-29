from pathlib import Path
import tempfile
import unittest

from ram_fi.evidence import MANIFEST, describe, seal, verify, write_json


class TestIntegrity(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.source = base / "media"
        self.source.write_bytes(b"abc")
        self.root = base / "report"
        (self.root / "images").mkdir(parents=True)
        self.image = self.root / "images" / "01"
        self.image.write_bytes(b"example")
        write_json(self.root / "report.json", {"decision": "inconclusive"})
        self.digest = seal(self.root, describe(self.source))

    def test_roundtrip_and_overwrite(self):
        verify(self.root, self.digest, self.source)
        with self.assertRaises(FileExistsError):
            seal(self.root, describe(self.source))

    def test_modification(self):
        self.image.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify(self.root, self.digest)

    def test_insertion_and_deletion(self):
        extra = self.root / "other"
        extra.touch()
        with self.assertRaises(ValueError):
            verify(self.root, self.digest)
        extra.unlink()
        self.image.unlink()
        with self.assertRaises(ValueError):
            verify(self.root, self.digest)

    def test_substituted_source(self):
        self.source.write_bytes(b"xyz")
        with self.assertRaises(ValueError):
            verify(self.root, self.digest, self.source)

    def test_resealed_manifest(self):
        (self.root / MANIFEST).write_bytes(b"{}")
        with self.assertRaises(ValueError):
            verify(self.root, self.digest)

    def test_nonfinite_report(self):
        with self.assertRaises(ValueError):
            write_json(self.root / "bad.json", {"confidence": float("nan")})
        self.assertFalse((self.root / "bad.json").exists())

    def test_symlinks(self):
        (self.root / "linked").symlink_to(self.source)
        with self.assertRaises(ValueError):
            verify(self.root, self.digest)
