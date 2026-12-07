"""Exercise hardware routing on a CPU host with the JAX device list stubbed."""
import contextlib
import importlib.util
import io
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

path = Path(__file__).resolve().parents[1] / "scripts" / "gpu_run.py"
spec = importlib.util.spec_from_file_location("gpu_run", path)
runner = importlib.util.module_from_spec(spec)
with patch.dict("sys.modules", jax=Mock()):
    spec.loader.exec_module(runner)


class GpuConfigTest(unittest.TestCase):
    def run_config(self, *capabilities, **settings):
        devices = [SimpleNamespace(compute_capability=c, device_kind=f"test-{c}")
                   for c in capabilities]
        with patch.dict(os.environ, settings, clear=True), \
             patch.object(runner.jax, "local_devices", return_value=devices) as detect, \
             contextlib.redirect_stdout(io.StringIO()):
            args = runner.configure()
            detect.assert_called_once_with(backend="gpu")
            return args, dict(os.environ)

    def test_modern_defaults(self):
        for cc in ("8.0", "9.0"):
            args, env = self.run_config(cc)
            self.assertEqual(args, ["--gpu_device=0", "--flash_attention_implementation=triton"])
            self.assertEqual(env["XLA_FLAGS"], "--xla_gpu_enable_triton_gemm=false")
            self.assertEqual(env["TF_FORCE_UNIFIED_MEMORY"], "false")
            self.assertEqual(env["XLA_CLIENT_MEM_FRACTION"], "0.95")

    def test_selected_device_and_unified_memory(self):
        args, env = self.run_config("9.0", "7.0", AF3_GPU_DEVICE="1",
                                    TF_FORCE_UNIFIED_MEMORY="true", XLA_CLIENT_MEM_FRACTION="2.0",
                                    XLA_FLAGS="--xla_dump_to=/tmp/test")
        self.assertEqual(args, ["--gpu_device=1", "--flash_attention_implementation=xla"])
        self.assertEqual(env["XLA_FLAGS"], "--xla_dump_to=/tmp/test "
                         "--xla_disable_hlo_passes=custom-kernel-fusion-rewriter")
        self.assertEqual(env["XLA_CLIENT_MEM_FRACTION"], "2.0")
        self.assertEqual(env["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")

    def test_explicit_flags(self):
        for cc, flag in [("7.5", "--xla_disable_hlo_passes=custom-kernel-fusion-rewriter,other"),
                         ("8.9", "--xla_gpu_enable_triton_gemm=true")]:
            _, env = self.run_config(cc, XLA_FLAGS=flag)
            self.assertEqual(env["XLA_FLAGS"], flag)
        args, _ = self.run_config("8.0", AF3_ATTENTION="cudnn")
        self.assertIn("--flash_attention_implementation=cudnn", args)

    def test_legacy_device(self):
        args, env = self.run_config("6.0")
        self.assertIn("--flash_attention_implementation=xla", args)
        self.assertNotIn("XLA_FLAGS", env)

    def test_invalid_configuration(self):
        for cc, settings in [
            ("5.2", {}), ("8.0", {"AF3_GPU_DEVICE": "-1"}), ("8.0", {"AF3_GPU_DEVICE": "1"}),
            ("7.0", {"AF3_ATTENTION": "triton"}), ("8.0", {"AF3_ATTENTION": "typo"}),
            ("7.0", {"XLA_FLAGS": "--xla_disable_hlo_passes=other"}),
        ]:
            with self.subTest(cc=cc, settings=settings), self.assertRaises(ValueError):
                self.run_config(cc, **settings)
