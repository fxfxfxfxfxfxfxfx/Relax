#!/usr/bin/env python3
"""Select a legal Hybrid-async topology from measured and published evidence.

The tool deliberately separates deterministic configuration validation from the
LLM decision. Kimi receives only normalized metadata and legal candidate IDs;
the shell configuration is rendered from the selected local candidate.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import yaml


SCHEMA_VERSION = 1
PROMPT_VERSION = 2
DEFAULT_API_BASE = "https://api.moonshot.cn/v1"
DEFAULT_MODEL = "kimi-k3"
DEFAULT_TIMEOUT_S = 600.0
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

CONFIG_KEYS = (
    "actor_gpus",
    "rollout_gpus",
    "actor_tp",
    "actor_pp",
    "actor_cp",
    "rollout_tp",
)

HISTORY_METRICS = (
    "steps",
    "weighted_actor_tokens_per_s",
    "weighted_step_tokens_per_s",
    "weighted_step_response_tokens_per_s",
    "perf/step_time/mean",
    "perf/step_time/median",
    "perf/actor_train_time/mean",
    "perf/log_probs_time/mean",
    "perf/rollout_time/mean",
    "perf/update_weights_time/mean",
    "perf/train_get_data_time/mean",
    "perf_detail/rollout/generate_time/mean/mean",
    "perf_detail/rollout/image_processor_time/mean/mean",
    "perf_detail/rollout/mm_encode_time/mean/mean",
    "rollout/response_lengths/mean",
)

TELEMETRY_FIELDS = (
    "interval",
    "group",
    "samples",
    "sm_mean_pct",
    "sm_nonzero_pct",
    "power_mean_w",
    "fb_max_mb",
    "rxpci_p95_mb_s",
    "txpci_p95_mb_s",
)


class AdvisorError(ValueError):
    """Raised when advisor input or output is unsafe or inconsistent."""


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise AdvisorError(f"{path} must contain a YAML object")
    return value


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise AdvisorError(f"{path} must contain a JSON object")
    return value


def require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AdvisorError(f"{name} must be an object")
    return value


def require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AdvisorError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_target(target: dict[str, Any]) -> None:
    if target.get("schema_version") != SCHEMA_VERSION:
        raise AdvisorError(f"target schema_version must be {SCHEMA_VERSION}")
    if target.get("mode") != "hybrid-async":
        raise AdvisorError("advisor only supports mode=hybrid-async")

    hardware = require_mapping(target.get("hardware"), "hardware")
    model = require_mapping(target.get("model"), "model")
    workload = require_mapping(target.get("workload"), "workload")
    baseline = require_mapping(target.get("baseline"), "baseline")
    search = require_mapping(target.get("search"), "search")

    require_positive_int(hardware.get("total_gpus"), "hardware.total_gpus")
    require_positive_int(hardware.get("gpu_memory_gib"), "hardware.gpu_memory_gib")
    require_positive_int(model.get("num_layers"), "model.num_layers")
    require_positive_int(model.get("num_attention_heads"), "model.num_attention_heads")
    require_positive_int(model.get("num_kv_heads"), "model.num_kv_heads")

    for key in (
        "rollout_batch_size",
        "samples_per_prompt",
        "global_batch_size",
        "max_prompt_tokens",
        "max_response_tokens",
        "max_context_tokens",
        "max_tokens_per_gpu",
        "num_iters_per_train_update",
    ):
        require_positive_int(workload.get(key), f"workload.{key}")
    if not isinstance(workload.get("max_staleness"), int) or workload["max_staleness"] < 0:
        raise AdvisorError("workload.max_staleness must be a non-negative integer")

    total_samples = workload["rollout_batch_size"] * workload["samples_per_prompt"]
    if total_samples % workload["global_batch_size"] != 0:
        raise AdvisorError("rollout_batch_size * samples_per_prompt must be divisible by global_batch_size")
    rollout_minis = total_samples // workload["global_batch_size"]
    if workload["rollout_batch_size"] % rollout_minis != 0:
        raise AdvisorError("rollout_batch_size must be divisible by the derived rollout mini count")

    for key in CONFIG_KEYS:
        require_positive_int(baseline.get(key), f"baseline.{key}")
    require_positive_int(search.get("actor_pp_size"), "search.actor_pp_size")
    for key in ("actor_tp_sizes", "actor_cp_sizes", "rollout_tp_sizes"):
        values = search.get(key)
        if not isinstance(values, list) or not values:
            raise AdvisorError(f"search.{key} must be a non-empty list")
        for index, value in enumerate(values):
            require_positive_int(value, f"search.{key}[{index}]")


def validate_evidence(evidence: dict[str, Any]) -> None:
    if evidence.get("schema_version") != SCHEMA_VERSION:
        raise AdvisorError(f"evidence schema_version must be {SCHEMA_VERSION}")
    records = evidence.get("records")
    if not isinstance(records, list) or not records:
        raise AdvisorError("evidence.records must be a non-empty list")
    seen_ids: set[str] = set()
    for index, record in enumerate(records):
        record = require_mapping(record, f"evidence.records[{index}]")
        evidence_id = record.get("id")
        if not isinstance(evidence_id, str) or not evidence_id:
            raise AdvisorError(f"evidence.records[{index}].id must be a non-empty string")
        if evidence_id in seen_ids:
            raise AdvisorError(f"duplicate evidence id: {evidence_id}")
        seen_ids.add(evidence_id)
        source = require_mapping(record.get("source"), f"evidence record {evidence_id}.source")
        if not isinstance(source.get("url"), str) or not source["url"].startswith("https://"):
            raise AdvisorError(f"evidence record {evidence_id} must have an https source URL")
        transferability = require_mapping(
            record.get("transferability"), f"evidence record {evidence_id}.transferability"
        )
        if not transferability.get("use") or not transferability.get("limitation"):
            raise AdvisorError(f"evidence record {evidence_id} must document use and limitation")


def config_id(config: dict[str, int]) -> str:
    return (
        f"a{config['actor_gpus']}-r{config['rollout_gpus']}"
        f"-atp{config['actor_tp']}-app{config['actor_pp']}"
        f"-acp{config['actor_cp']}-rtp{config['rollout_tp']}"
    )


def validate_config(config: dict[str, int], target: dict[str, Any]) -> dict[str, int]:
    hardware = target["hardware"]
    model = target["model"]
    workload = target["workload"]
    search = target["search"]

    for key in CONFIG_KEYS:
        require_positive_int(config.get(key), f"config.{key}")
    if config["actor_gpus"] + config["rollout_gpus"] != hardware["total_gpus"]:
        raise AdvisorError("actor_gpus + rollout_gpus must equal hardware.total_gpus")
    if config["actor_pp"] != search["actor_pp_size"]:
        raise AdvisorError("actor_pp is outside the configured search space")
    if config["actor_tp"] not in search["actor_tp_sizes"]:
        raise AdvisorError("actor_tp is outside the configured search space")
    if config["actor_cp"] not in search["actor_cp_sizes"]:
        raise AdvisorError("actor_cp is outside the configured search space")
    if config["rollout_tp"] not in search["rollout_tp_sizes"]:
        raise AdvisorError("rollout_tp is outside the configured search space")

    for name, tp in (("actor_tp", config["actor_tp"]), ("rollout_tp", config["rollout_tp"])):
        if model["num_attention_heads"] % tp != 0 or model["num_kv_heads"] % tp != 0:
            raise AdvisorError(f"{name} must divide both attention and KV heads")

    model_parallel = config["actor_tp"] * config["actor_pp"] * config["actor_cp"]
    if config["actor_gpus"] % model_parallel != 0:
        raise AdvisorError("actor GPU count must be divisible by TP * PP * CP")
    actor_dp = config["actor_gpus"] // model_parallel

    total_samples = workload["rollout_batch_size"] * workload["samples_per_prompt"]
    rollout_minis = total_samples // workload["global_batch_size"]
    mini_rollout_batch = workload["rollout_batch_size"] // rollout_minis
    mini_global_samples = mini_rollout_batch * workload["samples_per_prompt"]
    if mini_rollout_batch % actor_dp != 0 or mini_global_samples % actor_dp != 0:
        raise AdvisorError("derived actor DP must divide rollout mini prompt and sample counts")
    if workload["max_tokens_per_gpu"] * config["actor_cp"] < workload["max_context_tokens"]:
        raise AdvisorError("max_tokens_per_gpu * actor_cp must cover max_context_tokens")
    if config["rollout_gpus"] % config["rollout_tp"] != 0:
        raise AdvisorError("rollout GPU count must be divisible by rollout_tp")

    return {
        "actor_dp": actor_dp,
        "rollout_engines": config["rollout_gpus"] // config["rollout_tp"],
        "mini_rollout_batch_size": mini_rollout_batch,
        "mini_global_samples": mini_global_samples,
    }


def enumerate_candidates(target: dict[str, Any]) -> list[dict[str, Any]]:
    validate_target(target)
    total_gpus = target["hardware"]["total_gpus"]
    search = target["search"]
    baseline = {key: int(target["baseline"][key]) for key in CONFIG_KEYS}
    baseline_id = config_id(baseline)
    candidates: list[dict[str, Any]] = []

    for actor_gpus in range(1, total_gpus):
        rollout_gpus = total_gpus - actor_gpus
        for actor_tp in search["actor_tp_sizes"]:
            for actor_cp in search["actor_cp_sizes"]:
                for rollout_tp in search["rollout_tp_sizes"]:
                    config = {
                        "actor_gpus": actor_gpus,
                        "rollout_gpus": rollout_gpus,
                        "actor_tp": actor_tp,
                        "actor_pp": search["actor_pp_size"],
                        "actor_cp": actor_cp,
                        "rollout_tp": rollout_tp,
                    }
                    try:
                        derived = validate_config(config, target)
                    except AdvisorError:
                        continue
                    candidate_id = config_id(config)
                    memory_risk_reasons = []
                    if actor_tp < baseline["actor_tp"]:
                        memory_risk_reasons.append("actor_tp_reduction_replicates_more_model_state_per_gpu")
                    if rollout_tp < baseline["rollout_tp"]:
                        memory_risk_reasons.append("rollout_tp_reduction_replicates_more_model_state_per_gpu")
                    candidates.append(
                        {
                            "id": candidate_id,
                            "config": config,
                            "derived": derived,
                            "is_baseline": candidate_id == baseline_id,
                            "memory_risk": "higher" if memory_risk_reasons else "baseline_or_lower",
                            "memory_risk_reasons": memory_risk_reasons,
                        }
                    )
    candidates.sort(key=lambda item: item["id"])
    if not any(candidate["is_baseline"] for candidate in candidates):
        raise AdvisorError("baseline is not a legal candidate for the target")
    return candidates


def normalize_history(manifest: dict[str, Any], summary: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    hardware = require_mapping(manifest.get("hardware"), "manifest.hardware")
    runtime = require_mapping(manifest.get("runtime"), "manifest.runtime")
    workload = require_mapping(manifest.get("common_workload"), "manifest.common_workload")
    task = require_mapping(manifest.get("task21"), "manifest.task21")
    steady = require_mapping(
        require_mapping(summary.get("step_summary"), "summary.step_summary").get("steady"),
        "summary.step_summary.steady",
    )

    metrics = {key: steady[key] for key in HISTORY_METRICS if key in steady}
    telemetry = []
    for raw_row in summary.get("telemetry_summary", []):
        if not isinstance(raw_row, dict):
            continue
        if raw_row.get("interval") not in {"active", "generation", "train_tail"}:
            continue
        telemetry.append({key: raw_row[key] for key in TELEMETRY_FIELDS if key in raw_row})

    model_value = task.get("model", "Qwen3.5-9B")
    model_name = Path(model_value).name if isinstance(model_value, str) else "Qwen3.5-9B"
    normalized_runtime = {
        key: runtime[key]
        for key in ("python", "torch", "torch_cuda", "cuda_toolkit", "ray", "sglang", "transformers")
        if key in runtime
    }
    if isinstance(normalized_runtime.get("python"), str) and "/" in normalized_runtime["python"]:
        normalized_runtime["python"] = Path(normalized_runtime["python"]).name
    target_workload = require_mapping(target.get("workload"), "target.workload")
    comparison_keys = (
        "rollout_batch_size",
        "samples_per_prompt",
        "global_batch_size",
        "max_prompt_tokens",
        "max_response_tokens",
        "max_tokens_per_gpu",
    )
    workload_matches_target = all(workload.get(key) == target_workload.get(key) for key in comparison_keys)
    if workload_matches_target and task.get("max_context_tokens") == target_workload.get("max_context_tokens"):
        measurement_note = (
            "This local baseline matches the target workload and may be used for stage-balance and throughput "
            "reasoning. Preserve the reported run/window variance when estimating gains."
        )
    else:
        measurement_note = (
            "This short local run is a hardware-specific observation. Its response cap and measured step count "
            "differ from the target workload, so it is evidence of bottleneck direction rather than a speedup predictor."
        )
    return {
        "run_label": manifest.get("purpose", summary.get("name", "task21-baseline")),
        "relax_commit": manifest.get("relax_commit"),
        "hardware": {key: hardware[key] for key in ("gpus", "gpu_model", "nvlink", "driver") if key in hardware},
        "runtime": normalized_runtime,
        "workload": {
            key: workload[key]
            for key in (
                "num_rollout",
                "rollout_batch_size",
                "samples_per_prompt",
                "responses_per_step",
                "global_batch_size",
                "max_prompt_tokens",
                "max_response_tokens",
                "max_tokens_per_gpu",
            )
            if key in workload
        },
        "configuration": {
            "mode": task.get("mode"),
            "model": model_name,
            "resource_layout": task.get("resource_layout"),
            "max_staleness": task.get("max_staleness"),
            "num_iters_per_train_update": task.get("num_iters_per_train_update"),
            "max_context_tokens": task.get("max_context_tokens"),
            "sglang_mem_fraction_static": task.get("sglang_mem_fraction_static"),
        },
        "steady_metrics": metrics,
        "telemetry": telemetry,
        "measurement_note": measurement_note,
    }


def build_context(
    target: dict[str, Any],
    evidence: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    excluded_ids: set[str] | None = None,
) -> dict[str, Any]:
    validate_target(target)
    validate_evidence(evidence)
    excluded_ids = excluded_ids or set()
    all_candidates = enumerate_candidates(target)
    selectable = [candidate for candidate in all_candidates if candidate["id"] not in excluded_ids]
    if not selectable:
        raise AdvisorError("no selectable candidates remain")
    known_ids = {candidate["id"] for candidate in all_candidates}
    unknown_exclusions = excluded_ids - known_ids
    if unknown_exclusions:
        raise AdvisorError(f"unknown excluded candidate IDs: {sorted(unknown_exclusions)}")

    return {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "decision": (
            "Select the best static, legal configuration for a four-GPU Relax Hybrid-async run. "
            "The baseline is a valid choice when the evidence does not justify changing it."
        ),
        "objective": {
            "theory": "Minimize max(rollout service time, trainer service time) without changing effective workload.",
            **require_mapping(target.get("objective"), "target.objective"),
        },
        "target": {key: target[key] for key in ("name", "mode", "hardware", "model", "workload", "baseline")},
        "local_observation": normalize_history(manifest, summary, target),
        "external_evidence": evidence["records"],
        "candidate_constraints": {
            "actor_pp": target["search"]["actor_pp_size"],
            "workload_fields_are_fixed": True,
            "runtime_memory_check_required": True,
        },
        "candidates": selectable,
        "excluded_candidate_ids": sorted(excluded_ids),
    }


def recommendation_schema(candidate_ids: list[str], evidence_ids: list[str]) -> dict[str, Any]:
    return {
        "name": "hybrid_async_configuration_recommendation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "selected_candidate_id": {"type": "string", "enum": candidate_ids},
                "bottleneck": {
                    "type": "string",
                    "enum": ["trainer", "rollout", "balanced", "uncertain"],
                },
                "evidence_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": evidence_ids},
                    "minItems": 1,
                    "uniqueItems": True,
                },
                "rationale": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 6,
                },
                "transfer_risks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                },
                "expected_speedup_percent": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "low": {"type": "number"},
                        "high": {"type": "number"},
                    },
                    "required": ["low", "high"],
                },
            },
            "required": [
                "selected_candidate_id",
                "bottleneck",
                "evidence_ids",
                "rationale",
                "transfer_risks",
                "expected_speedup_percent",
            ],
        },
    }


def build_request(context: dict[str, Any], model: str) -> dict[str, Any]:
    candidate_ids = [candidate["id"] for candidate in context["candidates"]]
    evidence_ids = [record["id"] for record in context["external_evidence"]]
    system_prompt = (
        "You are a distributed RL systems configuration reviewer. Compare only the supplied, locally validated "
        "candidates and select exactly one candidate ID. Treat the baseline as an ordinary candidate: do not force a "
        "change and do not favor retention without evidence. Do not invent parameters, candidates, measurements, or "
        "source claims. Published results are directional mechanism evidence, not transferable speedup measurements."
    )
    task_prompt = (
        "Task: choose the static four-GPU Relax Hybrid-async topology most likely to maximize steady weighted response "
        "tokens per second without changing workload, staleness, update cadence, or correctness.\n\n"
        "Evaluation method:\n"
        "1. Infer the measured bottleneck before comparing candidates. Approximate trainer-side service from "
        "log_probs_time + actor_train_time + update_weights_time. Use train_wait_time as idle evidence; do not add it "
        "again to trainer service. Use rollout_time and rollout GPU utilization as rollout-side service evidence. "
        "End-to-end step_time is the final observed overlap result.\n"
        "2. Evaluate each candidate by mechanism. actor_dp changes trainer data parallel throughput; actor_tp and "
        "actor_cp change communication, model-state replication, and sequence partitioning; rollout_engines changes "
        "generation concurrency; lower rollout_tp replicates more model state per rollout GPU. Respect every supplied "
        "memory_risk and memory_risk_reasons field.\n"
        "3. Prefer a candidate only when its mechanism reduces the larger stage service time without making the peer "
        "stage or memory risk worse enough to erase the gain. A balanced baseline can be optimal even when individual "
        "GPU utilization is imperfect.\n"
        "4. Cite only supplied evidence IDs and apply each source's transferability limitation. Never use a published "
        "large-cluster speedup as the expected local gain.\n"
        "5. Return an expected speedup interval relative to the supplied baseline. If baseline is selected, use a "
        "range consistent with no material topology gain. If a non-baseline candidate is selected, identify its runtime "
        "preflight risk. The target improvement is an acceptance threshold, not a reason to exaggerate estimates.\n\n"
        "Input context JSON:\n"
        f"{json.dumps(context, ensure_ascii=False, sort_keys=True)}"
    )
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ],
        "reasoning_effort": "high",
        "max_completion_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": recommendation_schema(candidate_ids, evidence_ids),
        },
    }


def post_chat_completion(
    request: dict[str, Any],
    api_key: str,
    base_url: str,
    timeout_s: float,
    max_retries: int,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if not api_key:
        raise AdvisorError("MOONSHOT_API_KEY is required unless --dry-run is used")
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    owns_client = client is None
    client = client or httpx.Client(timeout=timeout_s)
    try:
        for attempt in range(max_retries + 1):
            try:
                response = client.post(
                    endpoint,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json=request,
                )
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                    sleep_fn(2**attempt)
                    continue
                response.raise_for_status()
                value = response.json()
                if not isinstance(value, dict):
                    raise AdvisorError("Kimi response must be a JSON object")
                return value
            except httpx.TransportError:
                if attempt >= max_retries:
                    raise
                sleep_fn(2**attempt)
        raise AssertionError("retry loop terminated unexpectedly")
    finally:
        if owns_client:
            client.close()


def parse_model_selection(api_response: dict[str, Any]) -> dict[str, Any]:
    try:
        choice = api_response["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise AdvisorError("Kimi response is missing choices[0].message.content") from exc
    if choice.get("finish_reason") == "length":
        raise AdvisorError("Kimi response was truncated before completing the structured output")
    if not isinstance(content, str):
        raise AdvisorError("Kimi message content must be a JSON string")
    try:
        selection = json.loads(content)
    except json.JSONDecodeError as exc:
        raise AdvisorError("Kimi message content is not valid JSON") from exc
    if not isinstance(selection, dict):
        raise AdvisorError("Kimi selection must be a JSON object")
    return selection


def validate_selection(selection: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    required_fields = {
        "selected_candidate_id",
        "bottleneck",
        "evidence_ids",
        "rationale",
        "transfer_risks",
        "expected_speedup_percent",
    }
    if set(selection) != required_fields:
        raise AdvisorError(f"Kimi selection fields must be {sorted(required_fields)}, got {sorted(selection)}")
    if selection["bottleneck"] not in {"trainer", "rollout", "balanced", "uncertain"}:
        raise AdvisorError(f"invalid bottleneck: {selection['bottleneck']!r}")
    candidates = {candidate["id"]: candidate for candidate in context["candidates"]}
    selected_id = selection.get("selected_candidate_id")
    if selected_id not in candidates:
        raise AdvisorError(f"Kimi selected unknown or unavailable candidate: {selected_id!r}")
    valid_evidence_ids = {record["id"] for record in context["external_evidence"]}
    selected_evidence = selection.get("evidence_ids")
    if not isinstance(selected_evidence, list) or not selected_evidence:
        raise AdvisorError("Kimi selection must cite at least one evidence ID")
    if len(set(selected_evidence)) != len(selected_evidence):
        raise AdvisorError("Kimi selection must not cite duplicate evidence IDs")
    unknown_evidence = set(selected_evidence) - valid_evidence_ids
    if unknown_evidence:
        raise AdvisorError(f"Kimi cited unknown evidence IDs: {sorted(unknown_evidence)}")
    rationale = selection.get("rationale")
    risks = selection.get("transfer_risks")
    if (
        not isinstance(rationale, list)
        or not 2 <= len(rationale) <= 6
        or not all(isinstance(value, str) and value.strip() for value in rationale)
    ):
        raise AdvisorError("Kimi rationale must contain two to six non-empty strings")
    if (
        not isinstance(risks, list)
        or not 1 <= len(risks) <= 5
        or not all(isinstance(value, str) and value.strip() for value in risks)
    ):
        raise AdvisorError("Kimi transfer_risks must contain one to five non-empty strings")
    speedup = require_mapping(selection.get("expected_speedup_percent"), "expected_speedup_percent")
    low = speedup.get("low")
    high = speedup.get("high")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in (low, high)):
        raise AdvisorError("expected speedup bounds must be numbers")
    if not math.isfinite(float(low)) or not math.isfinite(float(high)) or low > high:
        raise AdvisorError("expected speedup bounds must be finite and ordered")
    return candidates[selected_id]


def render_env(candidate: dict[str, Any]) -> str:
    config = candidate["config"]
    return "\n".join(
        [
            "# Generated by hybrid_async_config_advisor.py; numeric values come from a validated candidate.",
            f"export HYBRID_ACTOR_GPUS={config['actor_gpus']}",
            f"export HYBRID_ROLLOUT_GPUS={config['rollout_gpus']}",
            f"export HYBRID_ACTOR_TP_SIZE={config['actor_tp']}",
            f"export HYBRID_ACTOR_PP_SIZE={config['actor_pp']}",
            f"export HYBRID_ACTOR_CP_SIZE={config['actor_cp']}",
            f"export HYBRID_ROLLOUT_TP_SIZE={config['rollout_tp']}",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-spec",
        type=Path,
        default=repo_root / "scripts/training/multimodal/configs/task21-qwen35-9b-4xa800.yaml",
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=Path(__file__).with_name("hybrid_async_evidence.yaml"),
    )
    parser.add_argument("--baseline-manifest", type=Path, required=True)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--exclude-candidate", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true", help="write context/request without calling Kimi")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.timeout <= 0:
        raise AdvisorError("--timeout must be positive")
    if args.max_retries < 0:
        raise AdvisorError("--max-retries must be non-negative")

    target = load_yaml(args.target_spec)
    evidence = load_yaml(args.evidence)
    manifest = load_json(args.baseline_manifest)
    summary = load_json(args.baseline_summary)
    context = build_context(target, evidence, manifest, summary, set(args.exclude_candidate))
    request = build_request(context, args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "context.json").write_text(json.dumps(context, indent=2, ensure_ascii=False) + "\n")
    (args.output_dir / "request.json").write_text(json.dumps(request, indent=2, ensure_ascii=False) + "\n")
    if args.dry_run:
        print(f"Wrote validated context and request to {args.output_dir}")
        return

    api_key = os.environ.get("MOONSHOT_API_KEY", "")
    api_response = post_chat_completion(
        request=request,
        api_key=api_key,
        base_url=args.api_base,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
    )
    (args.output_dir / "api-response.json").write_text(json.dumps(api_response, indent=2, ensure_ascii=False) + "\n")
    selection = parse_model_selection(api_response)
    candidate = validate_selection(selection, context)
    recommendation = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "selection": selection,
        "selected_candidate": candidate,
        "status": "baseline_retained" if candidate["is_baseline"] else "requires_runtime_preflight",
    }
    (args.output_dir / "recommendation.json").write_text(
        json.dumps(recommendation, indent=2, ensure_ascii=False) + "\n"
    )
    (args.output_dir / "selected.env").write_text(render_env(candidate))
    print(f"Selected {candidate['id']}; wrote recommendation and selected.env to {args.output_dir}")


if __name__ == "__main__":
    main()
