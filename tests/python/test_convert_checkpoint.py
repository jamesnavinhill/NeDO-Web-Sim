"""Dependency-free regression tests for checkpoint identity validation."""
import importlib.util
import pathlib
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "convert_checkpoint", pathlib.Path(__file__).resolve().parents[2] / "scripts" / "convert-checkpoint.py"
)
assert SPEC and SPEC.loader
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


class CheckpointIdentityTest(unittest.TestCase):
    def test_unknown_checkpoint_is_rejected_before_io(self):
        with tempfile.TemporaryDirectory() as directory:
            out = pathlib.Path(directory) / "out"
            for verify in (True, False):
                with self.subTest(verify=verify), self.assertRaisesRegex(ValueError, "Unknown checkpoint identifier"):
                    converter.convert(pathlib.Path(directory) / "missing.pt", out,
                                      verify_sha256=verify, checkpoint_name="2026-12-09")
            self.assertFalse(out.exists())

    def test_known_checkpoint_uses_its_own_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            source = pathlib.Path(directory) / "input.pt"
            source.write_bytes(b"not a checkpoint")
            out = pathlib.Path(directory) / "out"
            for name, metadata in converter.KNOWN_CHECKPOINTS.items():
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, metadata["sha256"]):
                    converter.convert(source, out, checkpoint_name=name)
            self.assertFalse(out.exists())
