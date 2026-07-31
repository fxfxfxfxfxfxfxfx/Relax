# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib.util
import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import httpx
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/tools/hybrid_async_config_advisor.py"
TARGET_PATH = REPO_ROOT / "scripts/training/multimodal/configs/task21-qwen35-9b-4xa800.yaml"
EVIDENCE_PATH = REPO_ROOT / "scripts/tools/hybrid_async_evidence.yaml"
LAUNCHER_PATH = REPO_ROOT / "scripts/training/multimodal/run-qwen35-9B-4xgpu-openr1mm-hybrid-async.sh"
BASE_LAUNCHER_PATH = REPO_ROOT / "scripts/training/multimodal/run-qwen35-9B-8xgpu-openr1mm-hybrid-async.sh"
BUNDLED_CONFIG_PATH = REPO_ROOT / "scripts/training/multimodal/configs/task21-qwen35-9b-4xa800-optimized.env"


def load_advisor():
    spec = importlib.util.spec_from_file_location("hybrid_async_config_advisor", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


advisor = load_advisor()


def test_default_api_base_matches_kimi_open_platform():
    assert advisor.DEFAULT_API_BASE == "https://api.moonshot.cn/v1"
    assert advisor.DEFAULT_TIMEOUT_S == 600.0


@pytest.fixture
def target():
    return advisor.load_yaml(TARGET_PATH)


@pytest.fixture
def evidence():
    return advisor.load_yaml(EVIDENCE_PATH)


@pytest.fixture
def manifest():
    return {
        "purpose": "short local baseline",
        "relax_commit": "deadbeef",
        "hardware": {"gpus": 4, "gpu_model": "A800", "nvlink": False, "driver": "1"},
        "runtime": {"python": "/private/bin/python", "torch": "2", "ray": "2", "sglang": "0.5"},
        "common_workload": {
            "num_rollout": 4,
            "rollout_batch_size": 4,
            "samples_per_prompt": 4,
            "responses_per_step": 16,
            "global_batch_size": 16,
            "max_prompt_tokens": 2048,
            "max_response_tokens": 1024,
            "max_tokens_per_gpu": 8192,
            "dataset": "/private/data.parquet",
        },
        "task21": {
            "mode": "hybrid-async",
            "model": "/private/Qwen3.5-9B",
            "resource_layout": "actor GPUs 0-1 TP2; rollout GPUs 2-3 TP2",
            "max_staleness": 2,
            "num_iters_per_train_update": 2,
            "max_context_tokens": 3072,
            "sglang_mem_fraction_static": 0.7,
            "log": "/private/train.log",
        },
    }


@pytest.fixture
def summary():
    return {
        "name": "task21",
        "inputs": {"events": "/private/events", "log": "/private/train.log"},
        "step_summary": {
            "steady": {
                "steps": 3,
                "weighted_step_response_tokens_per_s": 247.75,
                "perf/step_time/mean": 61.67,
                "perf/actor_train_time/mean": 36.26,
                "perf/rollout_time/mean": 11.91,
            }
        },
        "telemetry_summary": [
            {
                "interval": "active",
                "group": "actor",
                "samples": 10,
                "sm_mean_pct": 40,
                "sm_nonzero_pct": 75,
                "fb_max_mb": 53860,
                "start": "private timestamp",
            },
            {"interval": "startup", "group": "all", "samples": 10, "sm_mean_pct": 1},
        ],
    }


def build_test_context(target, evidence, manifest, summary):
    return advisor.build_context(target, evidence, manifest, summary)


def test_four_gpu_candidate_enumeration_matches_relax_constraints(target):
    candidates = advisor.enumerate_candidates(target)
    assert len(candidates) == 7
    assert sum(candidate["is_baseline"] for candidate in candidates) == 1
    assert not any(candidate["config"]["actor_gpus"] == 3 for candidate in candidates)
    assert any(
        candidate["config"]["actor_tp"] == 1 and candidate["derived"]["actor_dp"] == 2 for candidate in candidates
    )


def test_memory_risk_covers_actor_and_rollout_model_replication(target):
    candidates = advisor.enumerate_candidates(target)
    baseline = next(candidate for candidate in candidates if candidate["is_baseline"])
    rollout_tp1 = next(
        candidate
        for candidate in candidates
        if candidate["config"]["actor_tp"] == 2 and candidate["config"]["rollout_tp"] == 1
    )
    actor_tp1 = next(
        candidate
        for candidate in candidates
        if candidate["config"]["actor_tp"] == 1 and candidate["config"]["rollout_tp"] == 2
    )
    assert baseline["memory_risk"] == "baseline_or_lower"
    assert baseline["memory_risk_reasons"] == []
    assert rollout_tp1["memory_risk"] == "higher"
    assert "rollout_tp_reduction" in rollout_tp1["memory_risk_reasons"][0]
    assert actor_tp1["memory_risk"] == "higher"
    assert "actor_tp_reduction" in actor_tp1["memory_risk_reasons"][0]


def test_invalid_actor_dp_is_rejected(target):
    config = {
        "actor_gpus": 3,
        "rollout_gpus": 1,
        "actor_tp": 1,
        "actor_pp": 1,
        "actor_cp": 1,
        "rollout_tp": 1,
    }
    with pytest.raises(advisor.AdvisorError, match="actor DP"):
        advisor.validate_config(config, target)


def test_target_rejects_non_hybrid_mode(target):
    invalid = deepcopy(target)
    invalid["mode"] = "colocate"
    with pytest.raises(advisor.AdvisorError, match="mode=hybrid-async"):
        advisor.validate_target(invalid)


def test_context_is_path_and_secret_free(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    serialized = json.dumps(context)
    assert "/private/" not in serialized
    assert "data.parquet" not in serialized
    assert "Qwen3.5-9B" in serialized
    assert sum(candidate["is_baseline"] for candidate in context["candidates"]) == 1
    assert "differ from the target workload" in context["local_observation"]["measurement_note"]


def test_context_recognizes_target_matching_baseline(target, evidence, manifest, summary):
    matching_manifest = deepcopy(manifest)
    matching_manifest["common_workload"].update(
        {
            "max_response_tokens": target["workload"]["max_response_tokens"],
            "max_tokens_per_gpu": target["workload"]["max_tokens_per_gpu"],
        }
    )
    matching_manifest["task21"]["max_context_tokens"] = target["workload"]["max_context_tokens"]
    context = build_test_context(target, evidence, matching_manifest, summary)
    assert "matches the target workload" in context["local_observation"]["measurement_note"]


def test_request_schema_includes_baseline_and_alternatives(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    request = advisor.build_request(context, "kimi-k3")
    allowed = request["response_format"]["json_schema"]["schema"]["properties"]["selected_candidate_id"]["enum"]
    baseline_id = advisor.config_id(target["baseline"])
    assert baseline_id in allowed
    assert set(allowed) == {candidate["id"] for candidate in context["candidates"]}
    assert "Authorization" not in json.dumps(request)
    assert request["max_completion_tokens"] == 4096
    assert "max_tokens" not in request
    assert context["prompt_version"] == advisor.PROMPT_VERSION
    user_prompt = request["messages"][1]["content"]
    assert "log_probs_time + actor_train_time + update_weights_time" in user_prompt
    assert "do not add it again" in user_prompt
    assert "Treat the baseline as an ordinary candidate" in request["messages"][0]["content"]
    assert "acceptance threshold" in user_prompt


def valid_selection(context):
    return {
        "selected_candidate_id": context["candidates"][0]["id"],
        "bottleneck": "trainer",
        "evidence_ids": [context["external_evidence"][0]["id"]],
        "rationale": ["The trainer is slower.", "The candidate changes legal parallelism."],
        "transfer_risks": ["Published clusters are larger."],
        "expected_speedup_percent": {"low": 5, "high": 20},
    }


def test_selection_accepts_baseline_candidate(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    selection = valid_selection(context)
    selection["selected_candidate_id"] = advisor.config_id(target["baseline"])
    selected = advisor.validate_selection(selection, context)
    assert selected["is_baseline"] is True


def test_selection_rejects_unknown_candidate(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    selection = valid_selection(context)
    selection["selected_candidate_id"] = "invented-candidate"
    with pytest.raises(advisor.AdvisorError, match="unknown or unavailable"):
        advisor.validate_selection(selection, context)


def test_selection_rejects_unknown_evidence(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    selection = valid_selection(context)
    selection["evidence_ids"] = ["invented-source"]
    with pytest.raises(advisor.AdvisorError, match="unknown evidence"):
        advisor.validate_selection(selection, context)


def test_selection_rejects_extra_fields(target, evidence, manifest, summary):
    context = build_test_context(target, evidence, manifest, summary)
    selection = valid_selection(context)
    selection["invented"] = True
    with pytest.raises(advisor.AdvisorError, match="selection fields"):
        advisor.validate_selection(selection, context)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("rationale", ["only one"], "rationale"),
        ("rationale", ["valid", ""], "rationale"),
        ("transfer_risks", [], "transfer_risks"),
        ("transfer_risks", ["   "], "transfer_risks"),
    ],
)
def test_selection_rejects_invalid_explanation_lists(target, evidence, manifest, summary, field, value, message):
    context = build_test_context(target, evidence, manifest, summary)
    selection = valid_selection(context)
    selection[field] = value
    with pytest.raises(advisor.AdvisorError, match=message):
        advisor.validate_selection(selection, context)


def test_parse_model_selection_rejects_malformed_content():
    with pytest.raises(advisor.AdvisorError, match="not valid JSON"):
        advisor.parse_model_selection({"choices": [{"message": {"content": "not-json"}}]})


def test_parse_model_selection_rejects_truncated_content():
    response = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": '{"selected_candidate_id":'},
            }
        ]
    }
    with pytest.raises(advisor.AdvisorError, match="truncated"):
        advisor.parse_model_selection(response)


def test_chat_completion_retries_without_persisting_key():
    attempts = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = advisor.post_chat_completion(
        request={"model": "kimi-k3"},
        api_key="test-secret",
        base_url="https://example.test/v1",
        timeout_s=1,
        max_retries=1,
        client=client,
        sleep_fn=lambda _: None,
    )
    client.close()
    assert len(attempts) == 2
    assert attempts[0].headers["Authorization"] == "Bearer test-secret"
    assert result["choices"][0]["message"]["content"] == "{}"


def test_render_env_exports_only_validated_numeric_config(target):
    candidate = next(candidate for candidate in advisor.enumerate_candidates(target) if not candidate["is_baseline"])
    rendered = advisor.render_env(candidate)
    assert "export HYBRID_ACTOR_GPUS=" in rendered
    assert candidate["id"] not in rendered
    for line in rendered.splitlines():
        if line.startswith("export "):
            assert line.rsplit("=", 1)[1].isdigit()


def test_baseline_wrapper_exports_expected_profile(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "capture.json"
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/bin/sh\n"
        "python - \"$@\" <<'PY'\n"
        "import json, os, sys\n"
        "keys = [k for k in os.environ if k.startswith('HYBRID_') or k in "
        "{'NUM_GPUS', 'ROLLOUT_MAX_RESPONSE_LEN', 'NUM_ROLLOUT', 'SGLANG_DISABLE_RADIX_CACHE'}]\n"
        "data = {k: os.environ[k] for k in keys}\n"
        "data['mode'] = sys.argv[-1]\n"
        "open(os.environ['CAPTURE'], 'w').write(json.dumps(data))\n"
        "PY\n"
    )
    fake_bash.chmod(0o755)
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "HOME": str(tmp_path),
    }
    subprocess.run(["/bin/bash", str(LAUNCHER_PATH), "baseline"], env=env, check=True)
    values = json.loads(capture.read_text())
    assert values["NUM_GPUS"] == "4"
    assert values["NUM_ROLLOUT"] == "15"
    assert values["ROLLOUT_MAX_RESPONSE_LEN"] == "4096"
    assert values["HYBRID_ACTOR_GPUS"] == "2"
    assert values["HYBRID_ROLLOUT_GPUS"] == "2"
    assert values["HYBRID_ACTOR_TP_SIZE"] == "2"
    assert values["HYBRID_ACTOR_CP_SIZE"] == "1"
    assert values["HYBRID_ROLLOUT_TP_SIZE"] == "2"
    assert "SGLANG_DISABLE_RADIX_CACHE" not in values
    assert values["mode"] == "hybrid-async"


def test_optimized_wrapper_loads_advisor_env(tmp_path, target):
    candidate = next(candidate for candidate in advisor.enumerate_candidates(target) if not candidate["is_baseline"])
    config_path = tmp_path / "selected.env"
    config_path.write_text(advisor.render_env(candidate))
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "capture.json"
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/bin/sh\n"
        "python - <<'PY'\n"
        "import json, os\n"
        "keys = [k for k in os.environ if k.startswith('HYBRID_')]\n"
        "open(os.environ['CAPTURE'], 'w').write(json.dumps({k: os.environ[k] for k in keys}))\n"
        "PY\n"
    )
    fake_bash.chmod(0o755)
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "HOME": str(tmp_path),
        "TASK21_OPTIMIZED_CONFIG": str(config_path),
    }
    subprocess.run(["/bin/bash", str(LAUNCHER_PATH), "optimized"], env=env, check=True)
    values = json.loads(capture.read_text())
    assert values["HYBRID_ACTOR_GPUS"] == str(candidate["config"]["actor_gpus"])
    assert values["HYBRID_ROLLOUT_GPUS"] == str(candidate["config"]["rollout_gpus"])
    assert values["HYBRID_ACTOR_TP_SIZE"] == str(candidate["config"]["actor_tp"])
    assert values["HYBRID_ACTOR_CP_SIZE"] == str(candidate["config"]["actor_cp"])
    assert values["HYBRID_ROLLOUT_TP_SIZE"] == str(candidate["config"]["rollout_tp"])


@pytest.mark.parametrize(
    ("profile", "expected_mode"),
    [("sglang-overlap", "hybrid-async"), ("rollout-sglang-overlap", "rollout-only")],
)
def test_sglang_overlap_profiles_use_baseline_topology(tmp_path, profile, expected_mode):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture = tmp_path / "capture.json"
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/bin/sh\n"
        "python - \"$@\" <<'PY'\n"
        "import json, os, sys\n"
        "keys = [k for k in os.environ if k.startswith('HYBRID_') or k == 'SGLANG_DISABLE_RADIX_CACHE']\n"
        "data = {k: os.environ[k] for k in keys}\n"
        "data['mode'] = sys.argv[-1]\n"
        "open(os.environ['CAPTURE'], 'w').write(json.dumps(data))\n"
        "PY\n"
    )
    fake_bash.chmod(0o755)
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CAPTURE": str(capture),
        "HOME": str(tmp_path),
    }
    subprocess.run(["/bin/bash", str(LAUNCHER_PATH), profile], env=env, check=True)
    values = json.loads(capture.read_text())
    assert values == {
        "HYBRID_ACTOR_GPUS": "2",
        "HYBRID_ROLLOUT_GPUS": "2",
        "HYBRID_ACTOR_TP_SIZE": "2",
        "HYBRID_ACTOR_PP_SIZE": "1",
        "HYBRID_ACTOR_CP_SIZE": "1",
        "HYBRID_ROLLOUT_TP_SIZE": "2",
        "SGLANG_DISABLE_RADIX_CACHE": "1",
        "mode": expected_mode,
    }


def test_base_launcher_maps_overlap_env_to_sglang_flag():
    launcher = BASE_LAUNCHER_PATH.read_text()
    assert 'if [ "${SGLANG_DISABLE_RADIX_CACHE:-0}" = "1" ]; then' in launcher
    assert "SGLANG_ARGS+=(--sglang-disable-radix-cache)" in launcher


def test_bundled_selected_profile_matches_retained_baseline(target):
    exports = {}
    for line in BUNDLED_CONFIG_PATH.read_text().splitlines():
        if line.startswith("export "):
            key, value = line.removeprefix("export ").split("=", 1)
            exports[key] = value

    baseline = target["baseline"]
    assert exports == {
        "HYBRID_ACTOR_GPUS": str(baseline["actor_gpus"]),
        "HYBRID_ROLLOUT_GPUS": str(baseline["rollout_gpus"]),
        "HYBRID_ACTOR_TP_SIZE": str(baseline["actor_tp"]),
        "HYBRID_ACTOR_PP_SIZE": str(baseline["actor_pp"]),
        "HYBRID_ACTOR_CP_SIZE": str(baseline["actor_cp"]),
        "HYBRID_ROLLOUT_TP_SIZE": str(baseline["rollout_tp"]),
    }
