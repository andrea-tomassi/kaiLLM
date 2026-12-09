"""Ada (compute capability 8.9) takes the sm86 path: the launcher accepts it, the catalog and the extension build
resolve it to 8.6, and the runtime is told the card is 8.6 through one patched reader."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from kaillm import cli, gguf_extension as ext

PROJECT = Path(__file__).resolve().parents[1]
DEPLOYMENT = PROJECT / "runtime-source" / "deployment"


def load_deployment(name, alias=None):
    """Import a deployment module by file; `alias` registers it under the name sitecustomize uses."""
    spec = importlib.util.spec_from_file_location(f"_ada_{name}", DEPLOYMENT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    if alias:
        sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


def catalog_payload(tmp):
    """A payload whose catalog has an sm86 target, so target_environment has something to resolve."""
    root = Path(tmp)
    (root / "vllm_gguf_plugin").mkdir(parents=True)
    catalog = {"targets": {"8.6": {"environment": {"VLLM_GGUF_USE_CUDA": "1"}}}}
    (root / "deployment").mkdir()
    (root / "deployment" / "serving-catalog.json").write_text(json.dumps(catalog))
    return root


def install_fake_torch(reported):
    fake = types.ModuleType("torch")
    fake.cuda = types.SimpleNamespace()
    fake.cuda.get_device_capability = lambda device=None: reported
    return patch.dict(sys.modules, {"torch": fake})


class AdaGate(unittest.TestCase):
    def test_cli_choices_and_gate_accept_89(self):
        root = cli.parser()
        subparsers = next(action for action in root._actions if isinstance(action, argparse._SubParsersAction))
        serve = subparsers.choices["serve"]
        actions = {a.dest: a for a in serve._actions}
        self.assertIn("8.9", actions["compute_capability"].choices)
        gpu = {"compute_capability": "8.9", "total_memory_MiB": 16380, "name": "Ada"}
        args = serve.parse_args(["x.gguf", "--dry-run", "--compute-capability", "8.9"])
        with patch.object(cli, "query_gpu", return_value=gpu):
            try:
                cli.prepare_serve(args, [])
            except ValueError as error:
                self.fail(f"the launcher refused 8.9: {error}")
            except Exception:
                pass  # dry-run stops on model resolution; the gate is before that

    def test_catalog_resolves_89_to_the_sm86_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = catalog_payload(tmp)
            self.assertIsNotNone(ext.target_environment("8.9", payload))
            self.assertEqual(ext.target_environment("8.9", payload), ext.target_environment("8.6", payload))
            self.assertTrue(ext.wanted("8.9", payload))
            self.assertEqual(ext.decide("8.9", "/opt/cuda", payload)[0], "build")

    def test_other_capabilities_are_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = catalog_payload(tmp)
            self.assertIsNone(ext.target_environment("12.0", payload), "no target in this catalog: stays None")
            self.assertEqual(ext.decide("12.0", "/opt/cuda", payload), ("skip", "GGUF CUDA extension: not used on compute capability 12.0.", False))


class AdaRuntime(unittest.TestCase):
    def setUp(self):
        self.ada = load_deployment("ada_compat")
        self.ada._active = False

    def test_ada_reports_as_ampere_only_when_asked(self):
        with install_fake_torch((8, 9)), patch.dict(os.environ, {}, clear=True):
            self.assertFalse(self.ada.apply())
            import torch
            self.assertEqual(torch.cuda.get_device_capability(), (8, 9), "without the opt-in nothing changes")

        self.ada._active = False
        with install_fake_torch((8, 9)), patch.dict(os.environ, {"KAILLM_ADA_AS_AMPERE": "1"}):
            self.assertTrue(self.ada.apply())
            import torch
            self.assertEqual(torch.cuda.get_device_capability(), (8, 6))
            self.assertTrue(self.ada.apply(), "idempotent")

    def test_non_ada_devices_keep_their_capability(self):
        with install_fake_torch((12, 0)), patch.dict(os.environ, {"KAILLM_ADA_AS_AMPERE": "1"}):
            self.assertTrue(self.ada.apply())
            import torch
            self.assertEqual(torch.cuda.get_device_capability(), (12, 0))

    def test_sitecustomize_applies_the_patch(self):
        load_deployment("ada_compat", alias="ada_compat")._active = False
        with install_fake_torch((8, 9)), patch.dict(os.environ, {"KAILLM_ADA_AS_AMPERE": "1"}):
            load_deployment("sitecustomize")
            import torch
            self.assertEqual(torch.cuda.get_device_capability(), (8, 6))

    def test_sitecustomize_is_inert_without_the_opt_in(self):
        load_deployment("ada_compat", alias="ada_compat")._active = False
        with install_fake_torch((8, 9)), patch.dict(os.environ, {}, clear=True):
            load_deployment("sitecustomize")
            import torch
            self.assertEqual(torch.cuda.get_device_capability(), (8, 9))


if __name__ == "__main__":
    unittest.main()
