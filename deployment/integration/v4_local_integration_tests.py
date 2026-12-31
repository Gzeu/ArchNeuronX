#!/usr/bin/env python3
"""Self-contained local integration checks for ArchNeuronX v4 deployment assets.

Validates the real configuration files, the env-substitution loader, the legacy
integration suite's syntax, and optional performance artifacts produced by the
native build. Runs without external API servers or database services.
"""

import importlib.util
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"
SCRIPTS_DIR = REPO_ROOT / "scripts"
LEGACY_SUITE = REPO_ROOT / "deployment" / "integration" / "v4_integration_tests.py"


def load_config_module():
    path = SCRIPTS_DIR / "load_config.py"
    spec = importlib.util.spec_from_file_location("archneuronx_load_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_env_substitution(mod):
    os.environ["ARCHNEURONX_TEST_ENV"] = "integration-value"
    assert mod.substitute_env_vars("hello ${ARCHNEURONX_TEST_ENV}") == "hello integration-value"
    os.environ.pop("ARCHNEURONX_TEST_ENV", None)
    assert mod.substitute_env_vars("prefix-${ARCHNEURONX_TEST_ENV}") == "prefix-${ARCHNEURONX_TEST_ENV}"
    return {"name": "env_substitution", "success": True}


def check_json_configs():
    files = sorted(CONFIG_DIR.glob("*.json"))
    assert files, "No JSON configuration files found"
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data, f"Empty or invalid config: {path}"
    return {"name": "json_configs", "success": True, "files": [p.name for p in files]}


def check_yaml_configs(mod):
    files = sorted(CONFIG_DIR.glob("*.y*ml"))
    assert files, "No YAML configuration files found"
    for path in files:
        text = path.read_text(encoding="utf-8")
        for var in set(re.findall(r"\$\{([^}]+)\}", text)):
            os.environ.setdefault(var, "integration-placeholder")
        data = yaml.safe_load(mod.substitute_env_vars(text))
        assert isinstance(data, dict) and data, f"Empty or invalid YAML: {path}"
    return {"name": "yaml_configs", "success": True, "files": [p.name for p in files]}


def check_config_loader(mod):
    template = CONFIG_DIR / "live_trading_template.yaml"
    assert template.is_file(), f"Missing template: {template}"
    text = template.read_text(encoding="utf-8")
    for var in set(re.findall(r"\$\{([^}]+)\}", text)):
        os.environ[var] = "integration-placeholder"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rendered.yaml"
        assert mod.load_config(str(template), str(out)), "load_config failed"
        assert isinstance(yaml.safe_load(out.read_text(encoding="utf-8")), dict)
    return {"name": "config_loader", "success": True}


def check_legacy_suite_syntax():
    py_compile.compile(str(LEGACY_SUITE), doraise=True)
    return {"name": "legacy_suite_syntax", "success": True}


def check_cli_help():
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "bump_version.py"), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bump_version.py --help failed: {proc.stderr.strip()}"
    return {"name": "cli_help", "success": True}


def check_performance_artifacts():
    build_dir = REPO_ROOT / "build"
    candidates = sorted(build_dir.glob("performance_results.*")) if build_dir.is_dir() else []
    checked = []
    for path in candidates:
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            assert isinstance(data, (dict, list)), f"Invalid JSON artifact: {path}"
        elif path.suffix in (".txt", ".log"):
            assert path.stat().st_size > 0, f"Empty artifact: {path}"
        else:
            continue
        checked.append(path.name)
    return {"name": "performance_artifacts", "success": True, "files": checked}


def main():
    mod = load_config_module()
    checks = [
        ("check_env_substitution", lambda: check_env_substitution(mod)),
        ("check_json_configs", check_json_configs),
        ("check_yaml_configs", lambda: check_yaml_configs(mod)),
        ("check_config_loader", lambda: check_config_loader(mod)),
        ("check_legacy_suite_syntax", check_legacy_suite_syntax),
        ("check_cli_help", check_cli_help),
        ("check_performance_artifacts", check_performance_artifacts),
    ]
    results = {}
    for name, fn in checks:
        try:
            results[name] = fn()
        except Exception as exc:  # noqa: BLE001 - report each integration failure
            results[name] = {"name": name, "success": False, "error": str(exc)}
    passed = sum(1 for r in results.values() if r["success"])
    overall = passed == len(checks)
    summary = {
        "test_suite": "archneuronx_v4_local_integration",
        "total_tests": len(checks),
        "passed_tests": passed,
        "failed_tests": len(checks) - passed,
        "overall_success": overall,
        "results": results,
    }
    with open("integration_test_results.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Local integration tests: {passed}/{len(checks)} passed (overall={overall})", flush=True)
    for name, result in results.items():
        if result["success"]:
            print(f"  PASS {name}", flush=True)
        else:
            print(f"  FAIL {name}: {result['error']}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
