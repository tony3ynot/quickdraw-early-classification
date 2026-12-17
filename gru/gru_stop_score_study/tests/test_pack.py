import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from gru_stop.pack import pack


class ResultArchiveTests(unittest.TestCase):
    def test_archive_keeps_heads_and_records_but_not_predictions(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"gru_baseline";root.mkdir()
            (root/"results.json").write_text(json.dumps({"completed":True}))
            for directory in ("heads","records","predictions","features"):
                (root/directory).mkdir();(root/directory/"data.bin").write_bytes(b"fixture")
            archive=pack([root],Path(td)/"results.tar.gz")
            with tarfile.open(archive) as t:names=t.getnames()
            self.assertIn("gru_baseline/heads/data.bin",names)
            self.assertIn("gru_baseline/records/data.bin",names)
            self.assertFalse(any("/predictions/" in n or "/features/" in n for n in names))
            self.assertIn("provenance/source_provenance.json",names)
            with self.assertRaises(ValueError):pack([root],root/"nested.tar.gz")

    def test_incomplete_results_are_not_packaged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"run";root.mkdir();(root/"results.json").write_text("{}")
            with self.assertRaises(ValueError):pack([root],Path(td)/"partial.tar.gz")


if __name__ == "__main__":unittest.main()
