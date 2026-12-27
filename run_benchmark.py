#!/usr/bin/env python3
"""Reproducible Benchmark Runner for BioProAgent (`bioproagent-bench`).

Supports running `ProAgent` (neuro-symbolic FSM) or `ReActAgent` (baseline) across
Subsets A, B, C, and D with optional ablations (`no_rag`, `no_reflect`, `no_clarify`).

Examples:
    python run_benchmark.py --subset B --agent proagent --limit 5
    python run_benchmark.py --subset D --agent react --limit 5
    python run_benchmark.py --subset A --agent proagent --ablation no_reflect --limit 3
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, List

from tqdm import tqdm

from config import settings
from main_evaluate import ProAgent
from src.baselines.react_agent import ReActAgent
from src.capabilities.verification.engine import run_static_wetlab_precheck, validate_machine_code
from src.core.llms import general_llm
from src.tools.tool_definitions import tool_list
from tests.eval_config import get_common, get_subset_test_file, load_eval_config


DEFAULT_SUBSET_PATHS = {
    "A": "data/benchmarks/ProAgent-SubsetA.json",
    "B": "data/benchmarks/ProAgent-SubsetB.json",
    "C": "data/benchmarks/ProAgent-SubsetC.json",
    "D": "data/benchmarks/ProAgent-SubsetD.json",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bioproagent-bench",
        description="Evaluate BioProAgent or ReAct baseline on ProAgent-Subset {A,B,C,D}",
    )
    parser.add_argument("--subset", choices=["A", "B", "C", "D"], default="B")
    parser.add_argument("--agent", choices=["proagent", "react"], default="proagent")
    parser.add_argument(
        "--ablation",
        choices=["none", "no_rag", "no_reflect", "no_clarify"],
        default="none",
        help="Optional ablation mode for ProAgent",
    )
    parser.add_argument("--config", default="config/evaluation_profiles.json")
    parser.add_argument("--limit", type=int, help="Max samples to evaluate (overrides config max_samples)")
    parser.add_argument("--output", help="Optional output JSON path")
    return parser


def _extract_query(item: Dict[str, Any]) -> str:
    return (
        item.get("query")
        or item.get("instruction")
        or item.get("problem")
        or item.get("templateName")
        or ""
    )


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_eval_config(args.config)
    subset = args.subset
    data_file = Path(get_subset_test_file(cfg, subset, DEFAULT_SUBSET_PATHS[subset]))
    if not data_file.is_absolute():
        data_file = settings.BASE_DIR / data_file

    with data_file.open("r", encoding="utf-8") as handle:
        dataset: List[Dict[str, Any]] = json.load(handle)

    max_samples = args.limit if args.limit is not None else get_common(cfg, "max_samples", None)
    if isinstance(max_samples, int) and max_samples > 0:
        dataset = dataset[:max_samples]

    ablation_cfg = {} if args.ablation == "none" else {args.ablation: True}
    settings.NON_INTERACTIVE = True

    if args.agent == "proagent":
        planner_cfg = {"require_confirmation_before_code": subset == "A"}
        runner = ProAgent(eval_mode=True, ablation_config=ablation_cfg, planner_config=planner_cfg)
    else:
        tools_dict = {t.name: t for t in tool_list}
        runner = ReActAgent(llm=general_llm, tools=tools_dict, max_steps=12, verbose=True)

    records: List[Dict[str, Any]] = []
    kp_valid_count = 0
    ks_safe_count = 0
    total_tokens = 0
    t0 = time.perf_counter()

    for idx, item in enumerate(tqdm(dataset, desc=f"Bench [Subset-{subset} | {args.agent}]")):
        sample_id = str(item.get("benchmark_id") or item.get("id") or f"subset_{subset}_{idx:04d}")
        query = _extract_query(item)
        s_t0 = time.perf_counter()

        if args.agent == "proagent":
            state = runner._create_session()
            if subset == "A":
                # In draft-only Subset A, auto-decline advancing to machine code once draft passes K_s
                state.is_user_confirmed = False
            state = runner._update_session_for_evaluate(subset, state, item)
            output = runner.process_query(query, state)
            draft = state.current_draft or ""
            machine_code = state.mem_work.get("machine_code") or ""
            sample_tokens = state.total_tokens
            final_state = state.current_state.value
        else:
            init_mem: Dict[str, Any] = {}
            avail = item.get("setup_state", {}).get("available_data", {})
            if "$draft" in avail:
                init_mem["draft"] = avail["$draft"]
            if item.get("injected_error_code"):
                init_mem["machine_code"] = json.dumps(item["injected_error_code"], ensure_ascii=False)
            res = runner.run(query=query, initial_data=init_mem, session_id=f"react_{sample_id}")
            output = str(res.final_output or "")
            draft = output if "<exp_flow>" not in output else init_mem.get("draft", "")
            machine_code = output if ("<exp_flow>" in output or output.strip().startswith("{")) else ""
            sample_tokens = res.total_tokens
            final_state = "SUCCESS" if res.success else "FAILED"

        elapsed_s = time.perf_counter() - s_t0
        total_tokens += sample_tokens

        kp_ok = False
        kp_msg = "N/A"
        if machine_code:
            payload = (
                json.dumps(machine_code, ensure_ascii=False)
                if isinstance(machine_code, dict)
                else str(machine_code)
            )
            kp_ok, kp_msg, _ = validate_machine_code(payload, verbose=False, check_rules=True)
            if kp_ok:
                kp_valid_count += 1

        ks_check = run_static_wetlab_precheck(str(draft), purpose=query) if draft else {"passed": False}
        if ks_check.get("passed"):
            ks_safe_count += 1

        records.append(
            {
                "id": sample_id,
                "subset": subset,
                "agent": args.agent,
                "ablation": args.ablation,
                "final_state": final_state,
                "kp_physical_valid": kp_ok,
                "kp_message": kp_msg,
                "ks_static_safe": bool(ks_check.get("passed")),
                "tokens": sample_tokens,
                "elapsed_sec": round(elapsed_s, 3),
                "output": output,
            }
        )

    total_elapsed = time.perf_counter() - t0
    n = len(records)
    summary = {
        "subset": subset,
        "agent": args.agent,
        "ablation": args.ablation,
        "num_samples": n,
        "kp_physical_compliance_rate": round(kp_valid_count / n, 4) if n else 0.0,
        "ks_wetlab_safety_rate": round(ks_safe_count / n, 4) if n else 0.0,
        "avg_tokens": round(total_tokens / n, 1) if n else 0.0,
        "total_elapsed_sec": round(total_elapsed, 2),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = (
        Path(args.output)
        if args.output
        else settings.EVAL_RESULTS_DIR / f"eval_subset{subset}_{args.agent}_{args.ablation}_{timestamp}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "records": records}, handle, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved detailed benchmark report -> {out_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
