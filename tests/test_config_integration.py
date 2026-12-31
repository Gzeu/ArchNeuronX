"""Pytests for ArchNeuronX local deployment integration."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config_loader():
    import importlib.util

    path = REPO_ROOT / "scripts" / "load_config.py"
    spec = importlib.util.spec_from_file_location("archneuronx_load_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_substitute_env_vars(config_loader, monkeypatch):
    monkeypatch.setenv("ARCHNEURONX_PYTEST_VAR", "ok")
    assert config_loader.substitute_env_vars("v=${ARCHNEURONX_PYTEST_VAR}") == "v=ok"
    monkeypatch.delenv("ARCHNEURONX_PYTEST_VAR")
    assert config_loader.substitute_env_vars("v=${ARCHNEURONX_PYTEST_VAR}") == "v=${ARCHNEURONX_PYTEST_VAR}"


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "config").glob("*.json")))
def test_json_config_valid(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "config").glob("*.y*ml")))
def test_yaml_config_valid(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and data


def test_local_integration_suite():
    script = REPO_ROOT / "deployment" / "integration" / "v4_local_integration_tests.py"
    proc = subprocess.run([sys.executable, str(script)], cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((REPO_ROOT / "integration_test_results.json").read_text(encoding="utf-8"))
    assert summary["overall_success"] is True
    assert summary["failed_tests"] == 0
