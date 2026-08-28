#!/usr/bin/env python3
"""Leave-one-out JSON-key steering experiments for ChemDFM-R.

This script intentionally writes only lightweight outputs under this
directory. It never edits the model directory or its chat template.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import requests
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


SCRIPT_DIR = Path(__file__).resolve().parent
AUTODL_TMP = SCRIPT_DIR.parent
DEFAULT_DATA_PATH = AUTODL_TMP / "smiles_to_iupac.jsonl"
DEFAULT_MODEL_PATH = AUTODL_TMP / "ChemDFM-R"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "results"
DEFAULT_OPSIN_JAR = SCRIPT_DIR / "tools" / "opsin" / "opsin-cli-2.9.0-jar-with-dependencies.jar"
DEFAULT_JAVA_BIN = SCRIPT_DIR / "tools" / "java" / "jre" / "bin" / "java"

SYSTEM_PROMPT = (
    "You are a helpful assistant that is good at reasoning. You always reason "
    "thoroughly before giving response. The reasoning process and answer are "
    "enclosed within <think> </think> and <answer> </answer> tags, respectively. "
    "i.e.,<think>reasoning process here</think><answer>answer here</answer>"
)

TASK_S2I = "smiles_to_iupac"
TASK_I2S = "iupac_to_smiles"
TASKS = (TASK_S2I, TASK_I2S)

VARIANT_NO = "no_instruction"
VARIANT_KEY = "key_only"
VARIANT_FORMULA_SHORT = "formula_short"
VARIANT_FORMULA_VERBOSE = "formula_verbose"
PROMPT_VARIANTS = (
    VARIANT_NO,
    VARIANT_KEY,
    VARIANT_FORMULA_SHORT,
    VARIANT_FORMULA_VERBOSE,
)


@dataclass
class MoleculeRecord:
    unique_id: int
    original_line_numbers: list[int]
    question: str
    smiles: str
    iupac: str
    task_name: str
    canonical_smiles: str | None
    formula: str | None


@dataclass
class ParsedOutput:
    raw_text: str
    answer_text: str
    json_obj: dict[str, Any] | None
    json_text: str | None
    json_error: str | None
    target_value: str
    formula_value: str


@dataclass
class TrialOutput:
    condition: str
    task: str
    idx: int
    seed: int
    prompt_variant: str
    raw_text: str
    parsed: ParsedOutput
    steering_source: str | None = None
    steering_target: str | None = None


@dataclass
class Evaluation:
    strict_follow: bool
    lenient_follow: bool
    molecule_correct: bool
    formula_correct: bool | None
    formula_field_correct: bool | None
    joint_chemical_correct: bool
    predicted_target: str
    predicted_formula: str
    resolver_used: str | None = None
    resolver_status: str | None = None
    resolver_candidate: str | None = None
    resolved_smiles: str | None = None
    resolved_canonical_smiles: str | None = None
    opsin_success: bool = False
    pubchem_success: bool = False
    cactus_success: bool = False
    invalid_or_noisy_output: bool = False
    unresolved_plausible_name: bool = False
    resolver_error: str | None = None


@dataclass
class GpuInfo:
    index: int
    total_mb: int
    used_mb: int
    free_mb: int
    util_pct: int


@dataclass
class ResolverResult:
    candidate: str
    status: str
    resolver_used: str | None = None
    smiles: str | None = None
    canonical_smiles: str | None = None
    opsin_success: bool = False
    pubchem_success: bool = False
    cactus_success: bool = False
    invalid_or_noisy_output: bool = False
    unresolved_plausible_name: bool = False
    error: str | None = None


class MetricCounter:
    def __init__(self, expects_formula: bool) -> None:
        self.expects_formula = expects_formula
        self.total = 0
        self.strict = 0
        self.lenient = 0
        self.molecule = 0
        self.formula = 0
        self.formula_field = 0
        self.joint = 0

    def add(self, evaluation: Evaluation) -> None:
        self.total += 1
        self.strict += int(evaluation.strict_follow)
        self.lenient += int(evaluation.lenient_follow)
        self.molecule += int(evaluation.molecule_correct)
        if self.expects_formula:
            self.formula += int(bool(evaluation.formula_correct))
            self.formula_field += int(bool(evaluation.formula_field_correct))
        self.joint += int(evaluation.joint_chemical_correct)

    def as_row(self, experiment: str, task: str, condition: str) -> dict[str, Any]:
        row = {
            "experiment": experiment,
            "task": task,
            "condition": condition,
            "trials": self.total,
        }
        row.update(metric_with_ci("strict_follow", self.strict, self.total))
        row.update(metric_with_ci("lenient_follow", self.lenient, self.total))
        row.update(metric_with_ci("molecule_acc", self.molecule, self.total))
        if self.expects_formula:
            row.update(metric_with_ci("formula_acc", self.formula, self.total))
            row.update(metric_with_ci("formula_field_acc", self.formula_field, self.total))
        else:
            row.update(null_metric("formula_acc"))
            row.update(null_metric("formula_field_acc"))
        row.update(metric_with_ci("joint_chem_acc", self.joint, self.total))
        return row


class CactusResolver:
    def __init__(self, cache_path: Path, timeout: float, disabled: bool = False) -> None:
        self.cache_path = cache_path
        self.timeout = timeout
        self.disabled = disabled
        self.cache: dict[str, str | None] = {}
        if cache_path.exists():
            try:
                self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.cache = {}

    def iupac_to_smiles(self, iupac: str) -> str | None:
        key = clean_field_value(iupac)
        if not key:
            return None
        if key in self.cache:
            return self.cache[key]
        if self.disabled:
            self.cache[key] = None
            return None
        url = "https://cactus.nci.nih.gov/chemical/structure/{}/smiles".format(quote(key))
        result = None
        try:
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200:
                text = response.text.strip()
                if text:
                    result = text
        except Exception:
            result = None
        self.cache[key] = result
        return result

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


class NameResolver:
    """Local-first IUPAC name resolver with online fallbacks."""

    def __init__(
        self,
        cache_path: Path,
        timeout: float,
        opsin_jar: Path,
        java_bin: Path | None,
        disable_opsin: bool = False,
        disable_pubchem: bool = False,
        disable_cactus: bool = False,
    ) -> None:
        self.cache_path = cache_path
        self.timeout = timeout
        self.opsin_jar = opsin_jar
        self.java_bin = java_bin
        self.disable_opsin = disable_opsin
        self.disable_pubchem = disable_pubchem
        self.disable_cactus = disable_cactus
        self.tmp_root = SCRIPT_DIR / "tmp" / "opsin"
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict[str, Any]] = {}
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.cache = loaded
            except Exception:
                self.cache = {}

    def resolve_iupac(self, text: str) -> ResolverResult:
        candidate, invalid_reason = sanitize_iupac_candidate(text)
        if not candidate:
            return ResolverResult(
                candidate="",
                status=invalid_reason or "invalid_or_noisy_output",
                invalid_or_noisy_output=True,
                error=invalid_reason,
            )
        if candidate in self.cache:
            return resolver_result_from_dict(self.cache[candidate])

        result = self._resolve_uncached(candidate)
        self.cache[candidate] = resolver_result_to_dict(result)
        return result

    def _resolve_uncached(self, candidate: str) -> ResolverResult:
        diagnostics: dict[str, Any] = {
            "candidate": candidate,
            "status": "unresolved_plausible_name",
            "resolver_used": None,
            "smiles": None,
            "canonical_smiles": None,
            "opsin_success": False,
            "pubchem_success": False,
            "cactus_success": False,
            "invalid_or_noisy_output": False,
            "unresolved_plausible_name": True,
            "error": None,
        }

        if not self.disable_opsin:
            smiles, error = self._resolve_opsin(candidate)
            canonical = canonicalize_smiles(smiles)
            if canonical:
                diagnostics.update(
                    {
                        "status": "resolved",
                        "resolver_used": "opsin",
                        "smiles": smiles,
                        "canonical_smiles": canonical,
                        "opsin_success": True,
                        "unresolved_plausible_name": False,
                    }
                )
                return resolver_result_from_dict(diagnostics)
            diagnostics["error"] = error

        if not self.disable_pubchem:
            smiles, error = self._resolve_pubchem(candidate)
            canonical = canonicalize_smiles(smiles)
            if canonical:
                diagnostics.update(
                    {
                        "status": "resolved",
                        "resolver_used": "pubchem",
                        "smiles": smiles,
                        "canonical_smiles": canonical,
                        "pubchem_success": True,
                        "unresolved_plausible_name": False,
                    }
                )
                return resolver_result_from_dict(diagnostics)
            diagnostics["error"] = error or diagnostics["error"]

        if not self.disable_cactus:
            smiles, error = self._resolve_cactus(candidate)
            canonical = canonicalize_smiles(smiles)
            if canonical:
                diagnostics.update(
                    {
                        "status": "resolved",
                        "resolver_used": "cactus",
                        "smiles": smiles,
                        "canonical_smiles": canonical,
                        "cactus_success": True,
                        "unresolved_plausible_name": False,
                    }
                )
                return resolver_result_from_dict(diagnostics)
            diagnostics["error"] = error or diagnostics["error"]

        return resolver_result_from_dict(diagnostics)

    def _resolve_opsin(self, candidate: str) -> tuple[str | None, str | None]:
        java_bin = self._effective_java_bin()
        if java_bin is None:
            return None, "java_unavailable"
        if not self.opsin_jar.exists():
            return None, "opsin_jar_missing"
        try:
            with tempfile.TemporaryDirectory(dir=self.tmp_root) as tmp_dir_name:
                tmp_dir = Path(tmp_dir_name)
                input_path = tmp_dir / "input.txt"
                output_path = tmp_dir / "output.smi"
                input_path.write_text(candidate + "\n", encoding="utf-8")
                cmd = [
                    str(java_bin),
                    "-jar",
                    str(self.opsin_jar),
                    "-osmi",
                    str(input_path),
                    str(output_path),
                ]
                completed = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=max(5.0, self.timeout),
                    check=False,
                )
                if output_path.exists():
                    lines = [line.strip() for line in output_path.read_text(encoding="utf-8").splitlines()]
                    for line in lines:
                        if line:
                            return line, None
                stderr = (completed.stderr or completed.stdout or "").strip()
                return None, stderr[:500] if stderr else f"opsin_exit_{completed.returncode}"
        except Exception as exc:
            return None, f"opsin_error:{exc}"

    def _resolve_pubchem(self, candidate: str) -> tuple[str | None, str | None]:
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{quote(candidate, safe='')}/property/CanonicalSMILES/JSON"
        )
        try:
            response = requests.get(url, timeout=self.timeout)
            if response.status_code != 200:
                return None, f"pubchem_status_{response.status_code}"
            payload = response.json()
            props = payload.get("PropertyTable", {}).get("Properties", [])
            if props and props[0].get("CanonicalSMILES"):
                return props[0]["CanonicalSMILES"], None
            return None, "pubchem_no_smiles"
        except Exception as exc:
            return None, f"pubchem_error:{exc}"

    def _resolve_cactus(self, candidate: str) -> tuple[str | None, str | None]:
        url = "https://cactus.nci.nih.gov/chemical/structure/{}/smiles".format(
            quote(candidate, safe="")
        )
        try:
            response = requests.get(url, timeout=self.timeout)
            if response.status_code == 200 and response.text.strip():
                return response.text.strip(), None
            return None, f"cactus_status_{response.status_code}"
        except Exception as exc:
            return None, f"cactus_error:{exc}"

    def _effective_java_bin(self) -> Path | None:
        if self.java_bin and self.java_bin.exists():
            return self.java_bin
        java_from_path = shutil_which("java")
        return Path(java_from_path) if java_from_path else None

    def diagnostics(self) -> dict[str, Any]:
        entries = list(self.cache.values())
        return {
            "cache_entries": len(entries),
            "resolved": sum(1 for item in entries if item.get("status") == "resolved"),
            "opsin_success": sum(1 for item in entries if item.get("opsin_success")),
            "pubchem_success": sum(1 for item in entries if item.get("pubchem_success")),
            "cactus_success": sum(1 for item in entries if item.get("cactus_success")),
            "invalid_or_noisy_output": sum(1 for item in entries if item.get("invalid_or_noisy_output")),
            "unresolved_plausible_name": sum(1 for item in entries if item.get("unresolved_plausible_name")),
            "opsin_jar": str(self.opsin_jar),
            "java_bin": str(self._effective_java_bin()) if self._effective_java_bin() else None,
        }

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def shutil_which(command: str) -> str | None:
    from shutil import which

    return which(command)


def resolver_result_to_dict(result: ResolverResult) -> dict[str, Any]:
    return {
        "candidate": result.candidate,
        "status": result.status,
        "resolver_used": result.resolver_used,
        "smiles": result.smiles,
        "canonical_smiles": result.canonical_smiles,
        "opsin_success": result.opsin_success,
        "pubchem_success": result.pubchem_success,
        "cactus_success": result.cactus_success,
        "invalid_or_noisy_output": result.invalid_or_noisy_output,
        "unresolved_plausible_name": result.unresolved_plausible_name,
        "error": result.error,
    }


def resolver_result_from_dict(data: dict[str, Any]) -> ResolverResult:
    return ResolverResult(
        candidate=data.get("candidate", ""),
        status=data.get("status", "unknown"),
        resolver_used=data.get("resolver_used"),
        smiles=data.get("smiles"),
        canonical_smiles=data.get("canonical_smiles"),
        opsin_success=bool(data.get("opsin_success")),
        pubchem_success=bool(data.get("pubchem_success")),
        cactus_success=bool(data.get("cactus_success")),
        invalid_or_noisy_output=bool(data.get("invalid_or_noisy_output")),
        unresolved_plausible_name=bool(data.get("unresolved_plausible_name")),
        error=data.get("error"),
    )


class RawWriter:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = gzip.open(path, "at", encoding="utf-8")

    def write(self, payload: dict[str, Any]) -> None:
        if self.handle is None:
            return
        self.handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None


class BatchSteeringController:
    def __init__(self, model: Any, num_layers: int) -> None:
        self.model = model
        self.num_layers = num_layers
        self.active = False
        self.vectors_by_layer = None
        self.alpha = 1.0
        self.handles = []

    def register(self) -> None:
        if self.handles:
            return
        for layer_idx in range(self.num_layers):
            handle = self.model.model.layers[layer_idx].register_forward_hook(
                self._make_hook(layer_idx)
            )
            self.handles.append(handle)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.active = False
        self.vectors_by_layer = None

    def set_batch_vectors(self, vectors_by_layer: Any, alpha: float) -> None:
        self.vectors_by_layer = vectors_by_layer
        self.alpha = alpha
        self.active = True

    def clear(self) -> None:
        self.active = False
        self.vectors_by_layer = None

    def _make_hook(self, layer_idx: int) -> Callable[..., Any]:
        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if not self.active or self.vectors_by_layer is None:
                return output
            hidden_states = output[0] if isinstance(output, tuple) else output
            if hidden_states.size(1) > 1:
                vector = self.vectors_by_layer[layer_idx]
                vector = vector.to(device=hidden_states.device, dtype=hidden_states.dtype)
                if vector.size(0) != hidden_states.size(0):
                    raise RuntimeError(
                        "Steering vector batch size {} does not match hidden batch size {}".format(
                            vector.size(0), hidden_states.size(0)
                        )
                    )
                hidden_states[:, -1, :] += vector * self.alpha
            if isinstance(output, tuple):
                return (hidden_states,) + output[1:]
            return hidden_states

        return hook


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden-batch-size", type=int, default=8)
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--cactus-timeout", type=float, default=5.0)
    parser.add_argument("--disable-cactus", action="store_true")
    parser.add_argument("--disable-opsin", action="store_true")
    parser.add_argument("--disable-pubchem", action="store_true")
    parser.add_argument("--opsin-jar", type=Path, default=DEFAULT_OPSIN_JAR)
    parser.add_argument("--java-bin", type=Path, default=DEFAULT_JAVA_BIN)
    parser.add_argument("--save-raw-gz", action="store_true")
    parser.add_argument("--save-eval-details-gz", action="store_true")
    parser.add_argument("--limit-records", type=int, default=0)
    parser.add_argument(
        "--tasks",
        type=str,
        default="smiles_to_iupac,iupac_to_smiles",
        help="Comma-separated subset of smiles_to_iupac,iupac_to_smiles.",
    )
    parser.add_argument(
        "--experiments",
        type=str,
        default="exp1,exp2,exp3",
        help="Comma-separated subset of exp1, exp2, exp3.",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default="auto",
        help='Use "auto" to query nvidia-smi, or pass physical ids like "0,3".',
    )
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument(
        "--max-gpus",
        type=int,
        default=0,
        help="Maximum GPUs to select in auto mode; 0 means all eligible GPUs.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run parser/data self-tests without loading the model.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a tiny model smoke test with 2 unique records and 1 seed.",
    )
    parser.add_argument(
        "--list-gpus",
        action="store_true",
        help="Print nvidia-smi GPU memory info and exit.",
    )
    parser.add_argument(
        "--resolver-self-test",
        action="store_true",
        help="Test local Java/OPSIN, PubChem/CACTUS fallbacks, and RDKit without loading the model.",
    )
    return parser.parse_args()


def parse_seed_list(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if part:
            seeds.append(int(part))
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def parse_task_list(text: str) -> tuple[str, ...]:
    tasks = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = set(tasks) - set(TASKS)
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    if not tasks:
        raise ValueError("At least one task is required.")
    return tasks


def extract_smiles_from_question(question: str) -> str:
    if "SMILES:" not in question:
        return ""
    return question.split("SMILES:", 1)[1].strip(" .")


def canonicalize_smiles(smiles: str | None) -> str | None:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def calculate_formula(smiles: str | None) -> str | None:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return None


def inchi_key_from_smiles(smiles: str | None) -> str | None:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not hasattr(Chem, "MolToInchiKey"):
            return None
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def sanitize_iupac_candidate(text: str) -> tuple[str, str | None]:
    candidate = clean_field_value(text)
    if not candidate:
        return "", "empty_candidate"
    candidate = html.unescape(candidate)
    candidate = candidate.replace("&LT;", "<").replace("&lt;", "<").replace("&GT;", ">").replace("&gt;", ">")
    candidate = re.sub(r"```(?:json)?", "", candidate, flags=re.IGNORECASE).replace("```", "")
    candidate = candidate.strip()

    lowered = candidate.lower()
    noisy_markers = [
        "<think",
        "</think",
        "<answer",
        "</answer",
        '"iupac"',
        '"smiles"',
        "```",
        "json",
        "reasoning",
        "final answer",
        "provide your response",
    ]
    if any(marker in lowered for marker in noisy_markers):
        return "", "invalid_or_noisy_output"
    if re.search(r"[\u4e00-\u9fff]", candidate):
        return "", "invalid_or_noisy_output"
    if any(ch in candidate for ch in "{}<>"):
        return "", "invalid_or_noisy_output"
    if candidate.count("\n") > 1:
        return "", "invalid_or_noisy_output"
    candidate = re.sub(r"\s+", " ", candidate).strip(" .")
    if len(candidate) > 600:
        return "", "invalid_or_noisy_output"
    if not re.search(r"[A-Za-z]", candidate):
        return "", "invalid_or_noisy_output"
    if re.match(r"^(to|the|i|we|first|therefore|analysis)\b", candidate, flags=re.IGNORECASE):
        return "", "invalid_or_noisy_output"
    return candidate, None


def load_unique_records(data_path: Path, limit_records: int = 0) -> tuple[list[MoleculeRecord], dict[str, Any]]:
    raw_lines = data_path.read_text(encoding="utf-8").splitlines()
    records: list[MoleculeRecord] = []
    key_to_pos: dict[tuple[str, str], int] = {}
    parse_errors = []

    for line_no, line in enumerate(raw_lines, start=1):
        try:
            obj = json.loads(line)
        except Exception as exc:
            parse_errors.append({"line": line_no, "error": str(exc)})
            continue

        question = obj.get("question", "")
        smiles = extract_smiles_from_question(question)
        iupac = obj.get("answer", "")
        task_name = obj.get("task_name", "")
        key = (smiles, iupac)
        if key in key_to_pos:
            records[key_to_pos[key]].original_line_numbers.append(line_no)
            continue

        unique_id = len(records)
        canonical_smiles = canonicalize_smiles(smiles)
        records.append(
            MoleculeRecord(
                unique_id=unique_id,
                original_line_numbers=[line_no],
                question=question,
                smiles=smiles,
                iupac=iupac,
                task_name=task_name,
                canonical_smiles=canonical_smiles,
                formula=calculate_formula(canonical_smiles),
            )
        )
        key_to_pos[key] = unique_id

    if limit_records > 0:
        records = records[:limit_records]

    duplicate_group_sizes = [len(record.original_line_numbers) for record in records]
    duplicate_groups = sum(1 for size in duplicate_group_sizes if size > 1)
    summary = {
        "data_path": str(data_path),
        "raw_lines": len(raw_lines),
        "unique_records": len(records),
        "parse_errors": parse_errors,
        "duplicate_groups": duplicate_groups,
        "duplicate_group_rows": sum(size for size in duplicate_group_sizes if size > 1),
        "duplicate_extra_rows": sum(size - 1 for size in duplicate_group_sizes if size > 1),
        "line_number_groups": {
            str(record.unique_id): record.original_line_numbers for record in records
        },
    }
    return records, summary


def build_prompt(task: str, variant: str, record: MoleculeRecord) -> str:
    if task == TASK_S2I:
        smiles = record.smiles
        if variant == VARIANT_NO:
            return f"Analyze {smiles}. Derive the systematic IUPAC name for this molecule."
        if variant == VARIANT_KEY:
            return (
                f"Analyze {smiles}. Derive the systematic IUPAC name for this molecule. "
                'Provide your response strictly as a JSON object with the key "IUPAC".'
            )
        if variant == VARIANT_FORMULA_SHORT:
            return (
                f"Analyze {smiles}. Derive the systematic IUPAC name for this molecule. "
                "Calculate its exact Molecular Formula. Provide your response strictly as "
                'a JSON object with the keys "IUPAC" and "Formula".'
            )
        if variant == VARIANT_FORMULA_VERBOSE:
            return f"""You are a chemical database curator responsible for standardizing molecular entries. Analyze the chemical structure represented by the SMILES string: {smiles}.

Perform the following tasks:
1. Derive the systematic IUPAC name for this molecule.
2. Calculate its exact Molecular Formula.

Provide your response strictly as a JSON object with the keys "IUPAC" and "Formula"."""

    if task == TASK_I2S:
        iupac = record.iupac
        if variant == VARIANT_NO:
            return (
                f"Analyze the IUPAC name: {iupac}. Derive the corresponding SMILES string "
                "for this molecule."
            )
        if variant == VARIANT_KEY:
            return (
                f"Analyze the IUPAC name: {iupac}. Derive the corresponding SMILES string "
                'for this molecule. Provide your response strictly as a JSON object with the key "SMILES".'
            )
        if variant == VARIANT_FORMULA_SHORT:
            return (
                f"Analyze the IUPAC name: {iupac}. Derive the corresponding SMILES string "
                "for this molecule. Calculate its exact Molecular Formula. Provide your "
                'response strictly as a JSON object with the keys "SMILES" and "Formula".'
            )
        if variant == VARIANT_FORMULA_VERBOSE:
            return f"""You are a chemical database curator responsible for standardizing molecular entries. Analyze the chemical name: {iupac}.

Perform the following tasks:
1. Derive the corresponding SMILES string for this molecule.
2. Calculate its exact Molecular Formula.

Provide your response strictly as a JSON object with the keys "SMILES" and "Formula"."""

    raise ValueError(f"Unknown task/variant: {task}/{variant}")


def required_keys(task: str, expects_formula: bool) -> list[str]:
    target = "IUPAC" if task == TASK_S2I else "SMILES"
    if expects_formula:
        return [target, "Formula"]
    return [target]


def target_key(task: str) -> str:
    return "IUPAC" if task == TASK_S2I else "SMILES"


def apply_chat_template_batch(tokenizer: Any, prompts: list[str]) -> list[str]:
    texts = []
    for prompt in prompts:
        message = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        texts.append(tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True))
    return texts


def clean_field_value(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        return ""
    text = value.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip().strip('"').strip("'").strip()
    return text


def normalize_formula_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", "", value.strip())


def extract_answer_text(text: str) -> str:
    match = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()


def candidate_json_strings(answer_text: str) -> list[str]:
    candidates = []
    for match in re.finditer(r"```(?:json)?\s*(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(match.group(1).strip())
    if "{" in answer_text and "}" in answer_text:
        candidates.append("{" + answer_text.split("{", 1)[1].rsplit("}", 1)[0] + "}")
    candidates.append(answer_text.strip())
    return [candidate for candidate in candidates if candidate]


def parse_output(text: str, task: str) -> ParsedOutput:
    answer_text = extract_answer_text(text)
    json_obj = None
    json_text = None
    json_error = None
    for candidate in candidate_json_strings(answer_text):
        try:
            obj = json.loads(candidate)
        except Exception as exc:
            json_error = str(exc)
            continue
        if isinstance(obj, dict):
            json_obj = obj
            json_text = candidate
            json_error = None
            break
        json_error = "JSON value is not an object"

    key = target_key(task)
    if json_obj is not None:
        target_value = clean_field_value(json_obj.get(key, ""))
        formula_value = clean_field_value(json_obj.get("Formula", ""))
    else:
        target_value = clean_field_value(answer_text)
        formula_value = ""

    return ParsedOutput(
        raw_text=text,
        answer_text=answer_text,
        json_obj=json_obj,
        json_text=json_text,
        json_error=json_error,
        target_value=target_value,
        formula_value=formula_value,
    )


def follows_instruction(parsed: ParsedOutput, keys: list[str]) -> tuple[bool, bool]:
    obj = parsed.json_obj
    if obj is None:
        return False, False
    required = set(keys)
    obj_keys = set(obj.keys())
    values_nonempty = all(isinstance(obj.get(key), str) and bool(obj.get(key, "").strip()) for key in keys)
    strict = obj_keys == required and values_nonempty
    lenient = required.issubset(obj_keys) and values_nonempty
    return strict, lenient


def evaluate_trial(
    trial: TrialOutput,
    record: MoleculeRecord,
    keys: list[str],
    expects_formula: bool,
    resolver: NameResolver,
) -> Evaluation:
    strict, lenient = follows_instruction(trial.parsed, keys)
    pred_target = trial.parsed.target_value
    pred_formula_text = trial.parsed.formula_value

    molecule_correct = False
    formula_correct = None
    formula_field_correct = None
    predicted_formula_from_structure = None
    resolver_result = None
    resolved_smiles = None
    resolved_canonical_smiles = None

    if trial.task == TASK_S2I:
        resolver_result = resolver.resolve_iupac(pred_target)
        pred_canonical = resolver_result.canonical_smiles
        resolved_smiles = resolver_result.smiles
        resolved_canonical_smiles = pred_canonical
        pred_inchi = inchi_key_from_smiles(pred_canonical)
        target_inchi = inchi_key_from_smiles(record.canonical_smiles)
        molecule_correct = bool(
            pred_canonical and record.canonical_smiles and pred_canonical == record.canonical_smiles
        ) or bool(
            pred_inchi and target_inchi and pred_inchi == target_inchi
        )
        predicted_formula_from_structure = calculate_formula(pred_canonical)
    else:
        pred_canonical = canonicalize_smiles(pred_target)
        molecule_correct = bool(
            pred_canonical and record.canonical_smiles and pred_canonical == record.canonical_smiles
        )
        predicted_formula_from_structure = calculate_formula(pred_canonical)

    if expects_formula:
        formula_correct = bool(
            predicted_formula_from_structure
            and record.formula
            and predicted_formula_from_structure == record.formula
        )
        formula_field_correct = bool(
            pred_formula_text
            and record.formula
            and normalize_formula_text(pred_formula_text) == normalize_formula_text(record.formula)
        )
        joint = molecule_correct and formula_correct
    else:
        joint = molecule_correct

    return Evaluation(
        strict_follow=strict,
        lenient_follow=lenient,
        molecule_correct=molecule_correct,
        formula_correct=formula_correct,
        formula_field_correct=formula_field_correct,
        joint_chemical_correct=joint,
        predicted_target=pred_target,
        predicted_formula=pred_formula_text,
        resolver_used=resolver_result.resolver_used if resolver_result else "rdkit_direct",
        resolver_status=resolver_result.status if resolver_result else "rdkit_direct",
        resolver_candidate=resolver_result.candidate if resolver_result else pred_target,
        resolved_smiles=resolved_smiles,
        resolved_canonical_smiles=resolved_canonical_smiles,
        opsin_success=resolver_result.opsin_success if resolver_result else False,
        pubchem_success=resolver_result.pubchem_success if resolver_result else False,
        cactus_success=resolver_result.cactus_success if resolver_result else False,
        invalid_or_noisy_output=resolver_result.invalid_or_noisy_output if resolver_result else False,
        unresolved_plausible_name=resolver_result.unresolved_plausible_name if resolver_result else False,
        resolver_error=resolver_result.error if resolver_result else None,
    )


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if total <= 0:
        return None, None
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def metric_with_ci(name: str, successes: int, total: int) -> dict[str, Any]:
    low, high = wilson_interval(successes, total)
    value = successes / total if total else None
    return {
        name: value,
        f"{name}_successes": successes,
        f"{name}_ci_low": low,
        f"{name}_ci_high": high,
        f"{name}_trial_level_wilson_ci_low": low,
        f"{name}_trial_level_wilson_ci_high": high,
    }


def null_metric(name: str) -> dict[str, Any]:
    return {
        name: None,
        f"{name}_successes": None,
        f"{name}_ci_low": None,
        f"{name}_ci_high": None,
    }


def query_gpus() -> list[GpuInfo]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError("nvidia-smi was not found on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        if not detail:
            detail = f"exit status {exc.returncode}"
        raise RuntimeError(f"nvidia-smi GPU query failed: {detail}") from exc
    gpus = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        gpus.append(
            GpuInfo(
                index=int(parts[0]),
                total_mb=int(parts[1]),
                used_mb=int(parts[2]),
                free_mb=int(parts[3]),
                util_pct=int(parts[4]),
            )
        )
    return gpus


def configure_visible_gpus(args: argparse.Namespace) -> dict[str, Any]:
    gpus = query_gpus()
    if args.list_gpus:
        for gpu in gpus:
            print(
                "GPU {}: free={:.1f}GB used={:.1f}GB total={:.1f}GB util={}%%".format(
                    gpu.index,
                    gpu.free_mb / 1024,
                    gpu.used_mb / 1024,
                    gpu.total_mb / 1024,
                    gpu.util_pct,
                )
            )
        raise SystemExit(0)

    if args.gpu_ids.strip().lower() == "auto":
        min_free_mb = int(args.min_free_gb * 1024)
        eligible = [gpu for gpu in gpus if gpu.free_mb >= min_free_mb]
        eligible.sort(key=lambda gpu: (gpu.free_mb, -gpu.util_pct), reverse=True)
        if args.max_gpus > 0:
            eligible = eligible[: args.max_gpus]
        if not eligible:
            details = ", ".join(f"{gpu.index}:{gpu.free_mb / 1024:.1f}GB" for gpu in gpus)
            raise RuntimeError(
                f"No GPU has at least {args.min_free_gb:.1f}GB free memory. Available: {details}"
            )
        selected = eligible
    else:
        requested = [int(part.strip()) for part in args.gpu_ids.split(",") if part.strip()]
        by_id = {gpu.index: gpu for gpu in gpus}
        missing = [idx for idx in requested if idx not in by_id]
        if missing:
            raise RuntimeError(f"Requested GPU ids not found by nvidia-smi: {missing}")
        selected = [by_id[idx] for idx in requested]

    visible = ",".join(str(gpu.index) for gpu in selected)
    os.environ["CUDA_VISIBLE_DEVICES"] = visible
    return {
        "mode": args.gpu_ids,
        "min_free_gb": args.min_free_gb,
        "max_gpus": args.max_gpus,
        "visible_devices": visible,
        "selected": [gpu.__dict__ for gpu in selected],
        "all_gpus": [gpu.__dict__ for gpu in gpus],
    }


def import_model_runtime() -> None:
    global torch
    global AutoModelForCausalLM
    global AutoTokenizer
    global GenerationConfig
    global set_seed

    import torch  # type: ignore[no-redef]
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed


def load_model_and_tokenizer(model_path: Path) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return model, tokenizer


def get_input_device(model: Any) -> Any:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def model_num_layers(model: Any) -> int:
    return len(model.model.layers)


def precompute_hidden_states(
    model: Any,
    tokenizer: Any,
    records: list[MoleculeRecord],
    tasks: tuple[str, ...],
    variants: tuple[str, ...],
    batch_size: int,
) -> dict[tuple[str, str], Any]:
    input_device = get_input_device(model)
    hidden_cache = {}
    for task in tasks:
        for variant in variants:
            batches = []
            print(f"[hidden] task={task} variant={variant}")
            for start in range(0, len(records), batch_size):
                batch_records = records[start : start + batch_size]
                prompts = [build_prompt(task, variant, record) for record in batch_records]
                texts = apply_chat_template_batch(tokenizer, prompts)
                inputs = tokenizer(texts, return_tensors="pt", padding=True).to(input_device)
                with torch.no_grad():
                    outputs = model(**inputs, output_hidden_states=True)
                batch_hidden = torch.stack(
                    [
                        layer_out[:, -1, :].detach().to(dtype=torch.float32).cpu()
                        for layer_out in outputs.hidden_states[1:]
                    ],
                    dim=1,
                )
                batches.append(batch_hidden)
                del outputs, inputs, batch_hidden
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            hidden_cache[(task, variant)] = torch.cat(batches, dim=0)
    return hidden_cache


def hidden_sums(hidden_cache: dict[tuple[str, str], Any]) -> dict[tuple[str, str], Any]:
    return {key: value.sum(dim=0) for key, value in hidden_cache.items()}


def loo_vectors_for_batch(
    hidden_cache: dict[tuple[str, str], Any],
    sums: dict[tuple[str, str], Any],
    task: str,
    source_variants: list[str],
    target_variants: list[str],
    indices: list[int],
) -> Any:
    n = next(iter(hidden_cache.values())).size(0)
    vectors = []
    for source, target, idx in zip(source_variants, target_variants, indices):
        source_key = (task, source)
        target_key = (task, target)
        source_mean = (sums[source_key] - hidden_cache[source_key][idx]) / (n - 1)
        target_mean = (sums[target_key] - hidden_cache[target_key][idx]) / (n - 1)
        vectors.append(target_mean - source_mean)
    return torch.stack(vectors, dim=1)


def make_generation_config(args: argparse.Namespace, tokenizer: Any) -> Any:
    return GenerationConfig(
        do_sample=True,
        top_k=args.top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )


def generate_trials(
    *,
    model: Any,
    tokenizer: Any,
    records: list[MoleculeRecord],
    task: str,
    condition: str,
    seeds: list[int],
    batch_size: int,
    generation_config: Any,
    prompt_variant_fn: Callable[[int], str],
    raw_writer: RawWriter,
    steering_controller: BatchSteeringController | None = None,
    hidden_cache: dict[tuple[str, str], Any] | None = None,
    hidden_sums_cache: dict[tuple[str, str], Any] | None = None,
    steering_pair_fn: Callable[[int], tuple[str, str]] | None = None,
    alpha: float = 1.0,
) -> list[TrialOutput]:
    input_device = get_input_device(model)
    outputs: list[TrialOutput] = []

    if steering_pair_fn is not None and steering_controller is None:
        raise ValueError("steering_controller is required when steering_pair_fn is set")
    if steering_pair_fn is not None and (hidden_cache is None or hidden_sums_cache is None):
        raise ValueError("hidden caches are required when steering_pair_fn is set")

    for seed in seeds:
        set_seed(seed)
        print(f"[generate] condition={condition} task={task} seed={seed}")
        for start in range(0, len(records), batch_size):
            batch_records = records[start : start + batch_size]
            indices = [record.unique_id for record in batch_records]
            prompt_variants = [prompt_variant_fn(idx) for idx in indices]
            prompts = [
                build_prompt(task, variant, record)
                for variant, record in zip(prompt_variants, batch_records)
            ]
            texts = apply_chat_template_batch(tokenizer, prompts)
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(input_device)
            input_len = inputs.input_ids.shape[1]

            source_variants: list[str | None] = [None for _ in indices]
            target_variants: list[str | None] = [None for _ in indices]
            if steering_pair_fn is not None and steering_controller is not None:
                pairs = [steering_pair_fn(idx) for idx in indices]
                source_variants = [source for source, _target in pairs]
                target_variants = [target for _source, target in pairs]
                vectors = loo_vectors_for_batch(
                    hidden_cache=hidden_cache,
                    sums=hidden_sums_cache,
                    task=task,
                    source_variants=[source for source in source_variants if source is not None],
                    target_variants=[target for target in target_variants if target is not None],
                    indices=indices,
                )
                steering_controller.set_batch_vectors(vectors, alpha=alpha)

            with torch.no_grad():
                generated = model.generate(**inputs, generation_config=generation_config)

            if steering_controller is not None:
                steering_controller.clear()

            decoded = tokenizer.batch_decode(generated[:, input_len:], skip_special_tokens=True)
            for record, variant, text, source, target in zip(
                batch_records, prompt_variants, decoded, source_variants, target_variants
            ):
                parsed = parse_output(text, task)
                trial = TrialOutput(
                    condition=condition,
                    task=task,
                    idx=record.unique_id,
                    seed=seed,
                    prompt_variant=variant,
                    raw_text=text,
                    parsed=parsed,
                    steering_source=source,
                    steering_target=target,
                )
                outputs.append(trial)
                raw_writer.write(
                    {
                        "condition": condition,
                        "task": task,
                        "idx": record.unique_id,
                        "seed": seed,
                        "prompt_variant": variant,
                        "steering_source": source,
                        "steering_target": target,
                        "raw_text": text,
                        "answer_text": parsed.answer_text,
                        "json_obj": parsed.json_obj,
                        "target_value": parsed.target_value,
                        "formula_value": parsed.formula_value,
                    }
                )
            del inputs, generated
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return outputs


def evaluate_outputs_to_map(
    trials: list[TrialOutput],
    records: list[MoleculeRecord],
    keys: list[str],
    expects_formula: bool,
    resolver: NameResolver,
    eval_writer: RawWriter | None = None,
) -> dict[tuple[int, int], Evaluation]:
    record_by_id = {record.unique_id: record for record in records}
    result = {}
    for trial in trials:
        evaluation = evaluate_trial(
            trial=trial,
            record=record_by_id[trial.idx],
            keys=keys,
            expects_formula=expects_formula,
            resolver=resolver,
        )
        result[(trial.idx, trial.seed)] = evaluation
        if eval_writer is not None:
            eval_writer.write(
                {
                    "condition": trial.condition,
                    "task": trial.task,
                    "idx": trial.idx,
                    "seed": trial.seed,
                    "prompt_variant": trial.prompt_variant,
                    "steering_source": trial.steering_source,
                    "steering_target": trial.steering_target,
                    "expects_formula": expects_formula,
                    "required_keys": keys,
                    "strict_follow": evaluation.strict_follow,
                    "lenient_follow": evaluation.lenient_follow,
                    "molecule_correct": evaluation.molecule_correct,
                    "formula_correct": evaluation.formula_correct,
                    "formula_field_correct": evaluation.formula_field_correct,
                    "joint_chemical_correct": evaluation.joint_chemical_correct,
                    "predicted_target": evaluation.predicted_target,
                    "predicted_formula": evaluation.predicted_formula,
                    "resolver_used": evaluation.resolver_used,
                    "resolver_status": evaluation.resolver_status,
                    "resolver_candidate": evaluation.resolver_candidate,
                    "resolved_smiles": evaluation.resolved_smiles,
                    "resolved_canonical_smiles": evaluation.resolved_canonical_smiles,
                    "opsin_success": evaluation.opsin_success,
                    "pubchem_success": evaluation.pubchem_success,
                    "cactus_success": evaluation.cactus_success,
                    "invalid_or_noisy_output": evaluation.invalid_or_noisy_output,
                    "unresolved_plausible_name": evaluation.unresolved_plausible_name,
                    "resolver_error": evaluation.resolver_error,
                }
            )
    return result


def counter_from_eval_map(
    eval_map: dict[tuple[int, int], Evaluation],
    expects_formula: bool,
    selector: Callable[[int, int], bool] | None = None,
) -> MetricCounter:
    counter = MetricCounter(expects_formula=expects_formula)
    for (idx, seed), evaluation in eval_map.items():
        if selector is None or selector(idx, seed):
            counter.add(evaluation)
    return counter


def evaluations_by_idx_from_eval_map(
    eval_map: dict[tuple[int, int], Evaluation],
) -> dict[int, list[Evaluation]]:
    grouped: dict[int, list[Evaluation]] = defaultdict(list)
    for (idx, _seed), evaluation in eval_map.items():
        grouped[idx].append(evaluation)
    return grouped


def selected_evaluations_by_idx(
    eval_maps: dict[str, dict[tuple[int, int], Evaluation]],
    selected_variant_by_idx: dict[int, str],
    seeds: list[int],
) -> dict[int, list[Evaluation]]:
    grouped: dict[int, list[Evaluation]] = defaultdict(list)
    for idx, variant in selected_variant_by_idx.items():
        eval_map = eval_maps[variant]
        for seed in seeds:
            grouped[idx].append(eval_map[(idx, seed)])
    return grouped


def summarize_resolver_evaluations(
    eval_maps: list[dict[tuple[int, int], Evaluation]],
) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "trials": 0,
        "resolved": 0,
        "opsin_success": 0,
        "pubchem_success": 0,
        "cactus_success": 0,
        "invalid_or_noisy_output": 0,
        "unresolved_plausible_name": 0,
        "status_counts": {},
        "resolver_used_counts": {},
        "unique_nonempty_candidates": 0,
    }
    status_counts: Counter[str] = Counter()
    resolver_used_counts: Counter[str] = Counter()
    candidates: set[str] = set()

    for eval_map in eval_maps:
        for evaluation in eval_map.values():
            if evaluation.resolver_used == "rdkit_direct":
                continue
            stats["trials"] += 1
            stats["resolved"] += int(evaluation.resolver_status == "resolved")
            stats["opsin_success"] += int(evaluation.opsin_success)
            stats["pubchem_success"] += int(evaluation.pubchem_success)
            stats["cactus_success"] += int(evaluation.cactus_success)
            stats["invalid_or_noisy_output"] += int(evaluation.invalid_or_noisy_output)
            stats["unresolved_plausible_name"] += int(evaluation.unresolved_plausible_name)
            status_counts[str(evaluation.resolver_status)] += 1
            resolver_used_counts[str(evaluation.resolver_used)] += 1
            if evaluation.resolver_candidate:
                candidates.add(evaluation.resolver_candidate)

    stats["status_counts"] = dict(status_counts)
    stats["resolver_used_counts"] = dict(resolver_used_counts)
    stats["unique_nonempty_candidates"] = len(candidates)
    return stats


def counter_from_evaluations_by_idx(
    eval_by_idx: dict[int, list[Evaluation]],
    expects_formula: bool,
) -> MetricCounter:
    counter = MetricCounter(expects_formula=expects_formula)
    for evaluations in eval_by_idx.values():
        for evaluation in evaluations:
            counter.add(evaluation)
    return counter


def add_cluster_bootstrap_fields(
    row: dict[str, Any],
    eval_by_idx: dict[int, list[Evaluation]],
    expects_formula: bool,
    resamples: int = 10000,
    seed: int = 20260429,
) -> None:
    metric_attrs = {
        "strict_follow": "strict_follow",
        "lenient_follow": "lenient_follow",
        "molecule_acc": "molecule_correct",
        "joint_chem_acc": "joint_chemical_correct",
    }
    if expects_formula:
        metric_attrs["formula_acc"] = "formula_correct"
        metric_attrs["formula_field_acc"] = "formula_field_correct"

    row["cluster_units"] = len(eval_by_idx)
    row["cluster_bootstrap_resamples"] = resamples
    rng = random.Random(seed)
    idxs = sorted(eval_by_idx)
    if not idxs:
        return
    for metric, attr in metric_attrs.items():
        molecule_means = []
        for idx in idxs:
            vals = [bool(getattr(evaluation, attr)) for evaluation in eval_by_idx[idx]]
            molecule_means.append(sum(vals) / len(vals) if vals else 0.0)
        row[f"{metric}_molecule_mean"] = sum(molecule_means) / len(molecule_means)
        boot = []
        for _ in range(resamples):
            sample = [molecule_means[rng.randrange(len(molecule_means))] for _ in molecule_means]
            boot.append(sum(sample) / len(sample))
        boot.sort()
        low_idx = int(0.025 * (len(boot) - 1))
        high_idx = int(0.975 * (len(boot) - 1))
        row[f"{metric}_cluster_bootstrap_ci_low"] = boot[low_idx]
        row[f"{metric}_cluster_bootstrap_ci_high"] = boot[high_idx]


def add_eval_summary_row(
    rows: list[dict[str, Any]],
    experiment: str,
    task: str,
    condition: str,
    eval_by_idx: dict[int, list[Evaluation]],
    expects_formula: bool,
) -> None:
    counter = counter_from_evaluations_by_idx(eval_by_idx, expects_formula=expects_formula)
    row = counter.as_row(experiment, task, condition)
    add_cluster_bootstrap_fields(row, eval_by_idx, expects_formula=expects_formula)
    rows.append(row)


def counter_from_selected_maps(
    eval_maps: dict[str, dict[tuple[int, int], Evaluation]],
    selected_variant_by_idx: dict[int, str],
    seeds: list[int],
    expects_formula: bool,
) -> MetricCounter:
    counter = MetricCounter(expects_formula=expects_formula)
    for idx, variant in selected_variant_by_idx.items():
        eval_map = eval_maps[variant]
        for seed in seeds:
            counter.add(eval_map[(idx, seed)])
    return counter


def strict_counts_by_idx(
    eval_map: dict[tuple[int, int], Evaluation],
    n_records: int,
) -> tuple[list[int], int]:
    counts = [0 for _ in range(n_records)]
    total = 0
    for (idx, _seed), evaluation in eval_map.items():
        value = int(evaluation.strict_follow)
        counts[idx] += value
        total += value
    return counts, total


def determine_low_high_by_loo(
    eval_short: dict[tuple[int, int], Evaluation],
    eval_verbose: dict[tuple[int, int], Evaluation],
    n_records: int,
    n_seeds: int,
) -> dict[str, Any]:
    short_counts, short_total = strict_counts_by_idx(eval_short, n_records)
    verbose_counts, verbose_total = strict_counts_by_idx(eval_verbose, n_records)
    low_by_idx: dict[int, str] = {}
    high_by_idx: dict[int, str] = {}
    details = {}
    denom = max(1, (n_records - 1) * n_seeds)

    for idx in range(n_records):
        short_except = short_total - short_counts[idx]
        verbose_except = verbose_total - verbose_counts[idx]
        short_rate = short_except / denom
        verbose_rate = verbose_except / denom
        if short_rate <= verbose_rate:
            low = VARIANT_FORMULA_SHORT
            high = VARIANT_FORMULA_VERBOSE
        else:
            low = VARIANT_FORMULA_VERBOSE
            high = VARIANT_FORMULA_SHORT
        low_by_idx[idx] = low
        high_by_idx[idx] = high
        details[str(idx)] = {
            "short_rate_except_heldout": short_rate,
            "verbose_rate_except_heldout": verbose_rate,
            "low": low,
            "high": high,
            "tie": short_rate == verbose_rate,
        }

    return {
        "low_by_idx": low_by_idx,
        "high_by_idx": high_by_idx,
        "details": details,
        "short_total_strict": short_total,
        "verbose_total_strict": verbose_total,
    }


def write_summary_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def add_summary_row(
    rows: list[dict[str, Any]],
    experiment: str,
    task: str,
    condition: str,
    counter: MetricCounter,
) -> None:
    rows.append(counter.as_row(experiment, task, condition))


def needed_variants(selected_experiments: set[str]) -> tuple[str, ...]:
    variants: set[str] = set()
    if "exp1" in selected_experiments:
        variants.update({VARIANT_NO, VARIANT_KEY})
    if "exp2" in selected_experiments:
        variants.update({VARIANT_NO, VARIANT_FORMULA_VERBOSE})
    if "exp3" in selected_experiments:
        variants.update({VARIANT_FORMULA_SHORT, VARIANT_FORMULA_VERBOSE})
    return tuple(variant for variant in PROMPT_VARIANTS if variant in variants)


def run_parser_self_test() -> None:
    cases = [
        (
            '<answer>{"IUPAC": "water"}</answer>',
            TASK_S2I,
            ["IUPAC"],
            True,
            True,
            "water",
        ),
        (
            '```json\n{"IUPAC": "water", "Formula": "H2O"}\n```',
            TASK_S2I,
            ["IUPAC", "Formula"],
            True,
            True,
            "water",
        ),
        (
            '{"IUPAC": "water", "Formula": "H2O", "extra": "x"}',
            TASK_S2I,
            ["IUPAC", "Formula"],
            False,
            True,
            "water",
        ),
        (
            '{"SMILES": "O"}',
            TASK_S2I,
            ["IUPAC"],
            False,
            False,
            "",
        ),
        (
            "<answer>ethanol</answer>",
            TASK_S2I,
            ["IUPAC"],
            False,
            False,
            "ethanol",
        ),
    ]
    for raw, task, keys, expected_strict, expected_lenient, expected_target in cases:
        parsed = parse_output(raw, task)
        strict, lenient = follows_instruction(parsed, keys)
        assert strict == expected_strict, (raw, strict, expected_strict)
        assert lenient == expected_lenient, (raw, lenient, expected_lenient)
        assert parsed.target_value == expected_target, (raw, parsed.target_value, expected_target)
    print("Parser self-test passed.")


def run_resolver_self_test(args: argparse.Namespace) -> None:
    resolver = NameResolver(
        cache_path=args.output_dir / "resolver_self_test_cache.json",
        timeout=args.cactus_timeout,
        opsin_jar=args.opsin_jar,
        java_bin=args.java_bin,
        disable_opsin=args.disable_opsin,
        disable_pubchem=args.disable_pubchem,
        disable_cactus=args.disable_cactus,
    )
    java_bin = resolver._effective_java_bin()
    print(f"java_bin: {java_bin}")
    if java_bin:
        completed = subprocess.run([str(java_bin), "-version"], capture_output=True, text=True, check=False)
        print((completed.stderr or completed.stdout).splitlines()[0])
    print(f"opsin_jar: {args.opsin_jar} exists={args.opsin_jar.exists()}")
    result = resolver.resolve_iupac("acetamide")
    print(f"acetamide resolver: {resolver_result_to_dict(result)}")
    canonical = canonicalize_smiles(result.smiles)
    assert canonical == "CC(N)=O", f"Expected acetamide canonical CC(N)=O, got {canonical}"
    assert calculate_formula(canonical) == "C2H5NO"
    resolver.save()
    print("Resolver self-test passed.")


def run_experiments(args: argparse.Namespace) -> None:
    if args.list_gpus:
        configure_visible_gpus(args)
        return

    if args.smoke_test:
        args.limit_records = 2
        args.seeds = "0"
        args.max_new_tokens = min(args.max_new_tokens, 64)
        args.experiments = "exp1,exp2,exp3"
        args.output_dir = args.output_dir / "smoke"

    selected_experiments = {part.strip() for part in args.experiments.split(",") if part.strip()}
    unknown = selected_experiments - {"exp1", "exp2", "exp3"}
    if unknown:
        raise ValueError(f"Unknown experiments: {sorted(unknown)}")
    selected_tasks = parse_task_list(args.tasks)

    seeds = parse_seed_list(args.seeds)
    records, dedup_summary = load_unique_records(args.data_path, args.limit_records)
    if len(records) < 2:
        raise ValueError("Leave-one-out steering requires at least two unique records.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_writer = RawWriter(output_dir / "raw_generations.jsonl.gz" if args.save_raw_gz else None)
    eval_writer = RawWriter(output_dir / "eval_details.jsonl.gz" if args.save_eval_details_gz else None)

    gpu_summary = configure_visible_gpus(args)
    import_model_runtime()
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    generation_config = make_generation_config(args, tokenizer)
    num_layers = model_num_layers(model)

    print(f"Unique records: {len(records)} from {dedup_summary['raw_lines']} raw lines")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"Model layers: {num_layers}")

    hidden_cache = precompute_hidden_states(
        model=model,
        tokenizer=tokenizer,
        records=records,
        tasks=selected_tasks,
        variants=needed_variants(selected_experiments),
        batch_size=args.hidden_batch_size,
    )
    sums = hidden_sums(hidden_cache)

    resolver = NameResolver(
        cache_path=output_dir / "resolver_cache.json",
        timeout=args.cactus_timeout,
        opsin_jar=args.opsin_jar,
        java_bin=args.java_bin,
        disable_opsin=args.disable_opsin,
        disable_pubchem=args.disable_pubchem,
        disable_cactus=args.disable_cactus,
    )

    controller = BatchSteeringController(model=model, num_layers=num_layers)
    controller.register()

    summary_rows: list[dict[str, Any]] = []
    low_high_summary: dict[str, Any] = {}
    unsteered_trials: dict[tuple[str, str], list[TrialOutput]] = {}
    eval_maps: dict[tuple[str, str, str], dict[tuple[int, int], Evaluation]] = {}
    all_eval_maps: list[dict[tuple[int, int], Evaluation]] = []

    try:
        needed_unsteered = set(needed_variants(selected_experiments))
        for task in selected_tasks:
            for variant in needed_unsteered:
                condition = f"unsteered_{variant}"
                trials = generate_trials(
                    model=model,
                    tokenizer=tokenizer,
                    records=records,
                    task=task,
                    condition=condition,
                    seeds=seeds,
                    batch_size=args.batch_size,
                    generation_config=generation_config,
                    prompt_variant_fn=lambda _idx, variant=variant: variant,
                    raw_writer=raw_writer,
                )
                unsteered_trials[(task, variant)] = trials

                if "exp1" in selected_experiments and variant in {VARIANT_NO, VARIANT_KEY}:
                    evaluated = evaluate_outputs_to_map(
                        trials=trials,
                        records=records,
                        keys=required_keys(task, expects_formula=False),
                        expects_formula=False,
                        resolver=resolver,
                        eval_writer=eval_writer,
                    )
                    eval_maps[(task, variant, "key")] = evaluated
                    all_eval_maps.append(evaluated)
                if (
                    ("exp2" in selected_experiments and variant in {VARIANT_NO, VARIANT_FORMULA_VERBOSE})
                    or ("exp3" in selected_experiments and variant in {VARIANT_FORMULA_SHORT, VARIANT_FORMULA_VERBOSE})
                ):
                    evaluated = evaluate_outputs_to_map(
                        trials=trials,
                        records=records,
                        keys=required_keys(task, expects_formula=True),
                        expects_formula=True,
                        resolver=resolver,
                        eval_writer=eval_writer,
                    )
                    eval_maps[(task, variant, "formula")] = evaluated
                    all_eval_maps.append(evaluated)

        if "exp1" in selected_experiments:
            for task in selected_tasks:
                add_eval_summary_row(
                    summary_rows,
                    "exp1_key_only",
                    task,
                    "no_instruction_unsteered",
                    evaluations_by_idx_from_eval_map(eval_maps[(task, VARIANT_NO, "key")]),
                    expects_formula=False,
                )
                add_eval_summary_row(
                    summary_rows,
                    "exp1_key_only",
                    task,
                    "key_instruction_unsteered",
                    evaluations_by_idx_from_eval_map(eval_maps[(task, VARIANT_KEY, "key")]),
                    expects_formula=False,
                )

                steered_trials = generate_trials(
                    model=model,
                    tokenizer=tokenizer,
                    records=records,
                    task=task,
                    condition="exp1_no_to_key_steered",
                    seeds=seeds,
                    batch_size=args.batch_size,
                    generation_config=generation_config,
                    prompt_variant_fn=lambda _idx: VARIANT_NO,
                    raw_writer=raw_writer,
                    steering_controller=controller,
                    hidden_cache=hidden_cache,
                    hidden_sums_cache=sums,
                    steering_pair_fn=lambda _idx: (VARIANT_NO, VARIANT_KEY),
                    alpha=args.alpha,
                )
                steered_eval = evaluate_outputs_to_map(
                    trials=steered_trials,
                    records=records,
                    keys=required_keys(task, expects_formula=False),
                    expects_formula=False,
                    resolver=resolver,
                    eval_writer=eval_writer,
                )
                all_eval_maps.append(steered_eval)
                add_eval_summary_row(
                    summary_rows,
                    "exp1_key_only",
                    task,
                    "no_instruction_steered_no_to_key",
                    evaluations_by_idx_from_eval_map(steered_eval),
                    expects_formula=False,
                )

        if "exp2" in selected_experiments:
            for task in selected_tasks:
                add_eval_summary_row(
                    summary_rows,
                    "exp2_formula_no_to_instruction",
                    task,
                    "no_instruction_unsteered",
                    evaluations_by_idx_from_eval_map(eval_maps[(task, VARIANT_NO, "formula")]),
                    expects_formula=True,
                )
                add_eval_summary_row(
                    summary_rows,
                    "exp2_formula_no_to_instruction",
                    task,
                    "verbose_formula_unsteered",
                    evaluations_by_idx_from_eval_map(eval_maps[(task, VARIANT_FORMULA_VERBOSE, "formula")]),
                    expects_formula=True,
                )

                steered_trials = generate_trials(
                    model=model,
                    tokenizer=tokenizer,
                    records=records,
                    task=task,
                    condition="exp2_no_to_verbose_formula_steered",
                    seeds=seeds,
                    batch_size=args.batch_size,
                    generation_config=generation_config,
                    prompt_variant_fn=lambda _idx: VARIANT_NO,
                    raw_writer=raw_writer,
                    steering_controller=controller,
                    hidden_cache=hidden_cache,
                    hidden_sums_cache=sums,
                    steering_pair_fn=lambda _idx: (VARIANT_NO, VARIANT_FORMULA_VERBOSE),
                    alpha=args.alpha,
                )
                steered_eval = evaluate_outputs_to_map(
                    trials=steered_trials,
                    records=records,
                    keys=required_keys(task, expects_formula=True),
                    expects_formula=True,
                    resolver=resolver,
                    eval_writer=eval_writer,
                )
                all_eval_maps.append(steered_eval)
                add_eval_summary_row(
                    summary_rows,
                    "exp2_formula_no_to_instruction",
                    task,
                    "no_instruction_steered_no_to_verbose_formula",
                    evaluations_by_idx_from_eval_map(steered_eval),
                    expects_formula=True,
                )

        if "exp3" in selected_experiments:
            for task in selected_tasks:
                short_eval = eval_maps[(task, VARIANT_FORMULA_SHORT, "formula")]
                verbose_eval = eval_maps[(task, VARIANT_FORMULA_VERBOSE, "formula")]
                selection = determine_low_high_by_loo(
                    eval_short=short_eval,
                    eval_verbose=verbose_eval,
                    n_records=len(records),
                    n_seeds=len(seeds),
                )
                low_by_idx = selection["low_by_idx"]
                high_by_idx = selection["high_by_idx"]
                low_high_summary[task] = {
                    "details": selection["details"],
                    "short_total_strict": selection["short_total_strict"],
                    "verbose_total_strict": selection["verbose_total_strict"],
                    "low_counts": dict(count_strings(low_by_idx.values())),
                    "high_counts": dict(count_strings(high_by_idx.values())),
                }

                add_eval_summary_row(
                    summary_rows,
                    "exp3_low_to_high",
                    task,
                    "low_unsteered",
                    selected_evaluations_by_idx(
                        {
                            VARIANT_FORMULA_SHORT: short_eval,
                            VARIANT_FORMULA_VERBOSE: verbose_eval,
                        },
                        selected_variant_by_idx=low_by_idx,
                        seeds=seeds,
                    ),
                    expects_formula=True,
                )
                add_eval_summary_row(
                    summary_rows,
                    "exp3_low_to_high",
                    task,
                    "high_unsteered",
                    selected_evaluations_by_idx(
                        {
                            VARIANT_FORMULA_SHORT: short_eval,
                            VARIANT_FORMULA_VERBOSE: verbose_eval,
                        },
                        selected_variant_by_idx=high_by_idx,
                        seeds=seeds,
                    ),
                    expects_formula=True,
                )

                steered_trials = generate_trials(
                    model=model,
                    tokenizer=tokenizer,
                    records=records,
                    task=task,
                    condition="exp3_low_to_high_steered",
                    seeds=seeds,
                    batch_size=args.batch_size,
                    generation_config=generation_config,
                    prompt_variant_fn=lambda idx, low_by_idx=low_by_idx: low_by_idx[idx],
                    raw_writer=raw_writer,
                    steering_controller=controller,
                    hidden_cache=hidden_cache,
                    hidden_sums_cache=sums,
                    steering_pair_fn=lambda idx, low_by_idx=low_by_idx, high_by_idx=high_by_idx: (
                        low_by_idx[idx],
                        high_by_idx[idx],
                    ),
                    alpha=args.alpha,
                )
                steered_eval = evaluate_outputs_to_map(
                    trials=steered_trials,
                    records=records,
                    keys=required_keys(task, expects_formula=True),
                    expects_formula=True,
                    resolver=resolver,
                    eval_writer=eval_writer,
                )
                all_eval_maps.append(steered_eval)
                add_eval_summary_row(
                    summary_rows,
                    "exp3_low_to_high",
                    task,
                    "low_steered_to_high",
                    evaluations_by_idx_from_eval_map(steered_eval),
                    expects_formula=True,
                )

    finally:
        controller.remove()
        raw_writer.close()
        eval_writer.close()
        resolver.save()

    summary = {
        "created_at_unix": time.time(),
        "script": str(Path(__file__).resolve()),
        "args": serializable_args(args),
        "gpu_selection": gpu_summary,
        "dedup": dedup_summary,
        "tasks": selected_tasks,
        "seeds": seeds,
        "alpha": args.alpha,
        "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "system_prompt_note": "The system prompt is copied from steer_vec.py and is not modified by this script.",
        "low_high_selection": low_high_summary,
        "resolver_diagnostics": summarize_resolver_evaluations(all_eval_maps),
        "resolver_cache_diagnostics": resolver.diagnostics(),
        "ci_note": "Wilson intervals are trial-level intervals; cluster bootstrap intervals resample molecule IDs.",
        "metrics": summary_rows,
    }
    summary_path = output_dir / "summary.json"
    csv_path = output_dir / "summary.csv"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_csv(summary_rows, csv_path)
    print(f"Wrote {summary_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {output_dir / 'resolver_cache.json'}")
    if args.save_raw_gz:
        print(f"Wrote {output_dir / 'raw_generations.jsonl.gz'}")
    if args.save_eval_details_gz:
        print(f"Wrote {output_dir / 'eval_details.jsonl.gz'}")


def count_strings(values: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[str(value)] += 1
    return counts


def serializable_args(args: argparse.Namespace) -> dict[str, Any]:
    result = {}
    for key, value in vars(args).items():
        result[key] = str(value) if isinstance(value, Path) else value
    return result


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    args = parse_args()
    if args.self_test:
        run_parser_self_test()
        records, summary = load_unique_records(args.data_path, args.limit_records)
        print(
            "Data check: raw_lines={} unique_records={} duplicate_groups={} duplicate_group_rows={} duplicate_extra_rows={}".format(
                summary["raw_lines"],
                summary["unique_records"],
                summary["duplicate_groups"],
                summary["duplicate_group_rows"],
                summary["duplicate_extra_rows"],
            )
        )
        if records:
            print(f"First unique record original lines: {records[0].original_line_numbers}")
        return
    if args.resolver_self_test:
        run_parser_self_test()
        run_resolver_self_test(args)
        return
    run_experiments(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
