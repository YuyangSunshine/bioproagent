"""Offline unit & integration test suite for BioProAgent (requires zero live API keys)."""

from __future__ import annotations

from dataclasses import dataclass
import json

from main_evaluate import ProAgent, SessionState
from src.capabilities.retrieval.knowledge_sources import Protocol_search, default_retriever
from src.capabilities.verification.engine import (
    fix_machine_code_core,
    run_static_wetlab_precheck,
    validate_machine_code,
)
from src.core.planner_transfer_matrix import (
    AdaptivePlanner,
    AgentState,
    ExecutionRecord,
    PlannerContext,
)


@dataclass
class _FakeLLMResponse:
    content: str
    response_metadata: dict = None

    def __post_init__(self):
        if self.response_metadata is None:
            self.response_metadata = {"token_usage": {"total_tokens": 42}}


class _DummyPlannerLLM:
    """Deterministic mock LLM for testing FSM transitions and end-to-end ProAgent execution."""

    def invoke(self, prompt: str) -> _FakeLLMResponse:
        if "## Type of intent" in prompt:
            if "hello" in prompt.lower():
                return _FakeLLMResponse("Hello! Ready to plan your wet-lab protocol.")
            return _FakeLLMResponse("[TASK]")
        # Force fallback to AdaptivePlanner's deterministic default state plans
        return _FakeLLMResponse("[]")


def test_lazy_imports_work_without_api_key():
    agent = ProAgent(eval_mode=True, llm=_DummyPlannerLLM())
    state = agent._create_session()
    assert isinstance(state, SessionState)
    assert state.current_state == AgentState.INIT


def test_fsm_priority_matrix_transitions():
    planner = AdaptivePlanner(tools_description="stub", llm=_DummyPlannerLLM())

    # 1. Ambiguous empty context -> CLARIFY_INTENT
    ctx = PlannerContext(session_id="s1", user_input="Run PCR")
    assert planner._infer_state(ctx) == AgentState.CLARIFY_INTENT

    # 2. Known exp_info, no draft -> DESIGN_DRAFT
    ctx.mem_work["exp_info"] = "Amplify 1kb target via standard Taq PCR"
    assert planner._infer_state(ctx) == AgentState.DESIGN_DRAFT

    # 3. Draft generated, not yet verified -> VERIFY_DRAFT
    ctx.mem_work["draft"] = "1. Prepare master mix.\n2. Run thermocycler."
    assert planner._infer_state(ctx) == AgentState.VERIFY_DRAFT

    # 4. Draft failed K_s -> RECTIFY_DRAFT
    ctx.mem_episodic.append(
        ExecutionRecord(
            tool="reflect_on_protocol",
            status="success",
            summary="fail",
            output={"status": "fail", "errors": [{"message": "Missing negative control"}]},
        )
    )
    assert planner._infer_state(ctx) == AgentState.RECTIFY_DRAFT

    # 5. Draft passed K_s -> DESIGN_CODE
    ctx.mem_episodic.append(
        ExecutionRecord(
            tool="reflect_on_protocol",
            status="success",
            summary="pass",
            output={"status": "pass"},
        )
    )
    assert planner._infer_state(ctx) == AgentState.DESIGN_CODE

    # 6. Machine code failed K_p -> RECTIFY_CODE (highest priority!)
    ctx.mem_work["machine_code"] = "<exp_flow>{}</exp_flow>"
    ctx.mem_work["kp_verification"] = {"status": "fail", "is_valid": False}
    assert planner._infer_state(ctx) == AgentState.RECTIFY_CODE

    # 7. Machine code passed K_p -> SUCCESS
    ctx.mem_work["kp_verification"] = {"status": "success", "is_valid": True}
    ctx.mem_episodic.append(
        ExecutionRecord(
            tool="validate_machine_code",
            status="success",
            summary="ok",
            output={"status": "success", "is_valid": True},
        )
    )
    assert planner._infer_state(ctx) == AgentState.SUCCESS


def test_symbolic_reference_resolution_including_last_tool_output():
    agent = ProAgent(eval_mode=True, llm=_DummyPlannerLLM())
    mem_work = {
        "draft": "Step 1: Mix reagents.",
        "ks_verification": {"status": "fail", "errors": [{"message": "Add volume"}]},
    }
    local_outputs = {0: "Aligned step 1"}
    resolved, missing = agent._psi_resolve_action(
        {
            "protocol": "$current_draft",
            "aligned": "$step_0",
            "request": "$last_tool_output(reflect_on_protocol)",
            "nonexistent": "$unknown_ref",
        },
        mem_work,
        local_outputs,
    )
    assert resolved["protocol"] == "Step 1: Mix reagents."
    assert resolved["aligned"] == "Aligned step 1"
    assert resolved["request"] == mem_work["ks_verification"]
    assert missing == ["$unknown_ref"]


def test_wetlab_static_precheck_catches_critical_hazards():
    unsafe_draft = (
        "1. Inoculate E. coli culture into 10 mL LB broth.\n"
        "2. Autoclave the culture flask at 121 °C for 20 min.\n"
        "3. Mix 500 µL sodium hypochlorite bleach with 500 µL 1M HCl."
    )
    report = run_static_wetlab_precheck(unsafe_draft, purpose="Bacterial culture")
    assert report["passed"] is False
    assert report["summary"]["critical"] >= 2


def test_dag_cycle_detection_and_deterministic_machine_code_fixer():
    broken_flow = {
        "nodes": [
            {
                "templateNodeId": 1,
                "resourceId": -99,
                "parameters": {
                    "workflowSteps": [
                        {"stepName": "Bad transfer", "volume": -250, "unit": "µL", "temperature_C": 999}
                    ]
                },
            },
            {"templateNodeId": 2, "resourceId": -1, "parameters": {"description": "Incubate"}},
        ],
        # Missing `consumables`, plus a directed cycle (1->2 and 2->1) and dangling edge (2->999)
        "connections": [
            {"sourceNodeId": 1, "targetNodeId": 2},
            {"sourceNodeId": 2, "targetNodeId": 1},
            {"sourceNodeId": 2, "targetNodeId": 999},
        ],
    }
    raw_payload = f"<exp_flow>\n{json.dumps(broken_flow)}\n</exp_flow>"

    ok_before, err_before, _ = validate_machine_code(raw_payload)
    assert ok_before is False
    assert "SchemaError" in err_before

    fixed_ok, fixed_msg, fixed_payload = fix_machine_code_core(raw_payload)
    assert fixed_ok is True, f"Expected auto-repair to pass validation, got: {fixed_msg}"

    ok_after, _, _ = validate_machine_code(fixed_payload)
    assert ok_after is True


def test_builtin_local_protocol_corpus_retriever():
    text = default_retriever.invoke("Toxicology cigarette aerosol cell viability")
    assert "Jove-protocol-4380" in text or "Extract" in text
    p_res = Protocol_search("metabolomics")
    assert isinstance(p_res, str) and len(p_res) > 10


def test_chat_intent_and_retry_counter():
    agent = ProAgent(eval_mode=True, llm=_DummyPlannerLLM())
    state = agent._create_session()
    reply = agent.process_query("Hello there!", state)
    assert "Ready to plan" in reply

    for _ in range(agent.max_tool_retries):
        agent._increment_tool_attempt(state, "generate_machine_code")
    assert agent._check_tool_retry_limit(state, "generate_machine_code") is True
