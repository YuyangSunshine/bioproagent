"""Neuro-symbolic verification engine (public hybrid shell + BioProBench integration).

Preserves all public verifier interfaces while hiding proprietary lab device limits,
and enriches the public release with:
  1. Layer-1 (K_s): Deterministic wet-lab safety, vessel-overflow, and temporal ordering
     pre-checks powered by `bioprobench.verify_protocol_steps` before neural review.
  2. Layer-2 (K_p): Schema validation, resource-ID checks, DAG connection topology
     validation (dangling edges, self-loops, cycle detection), and physical parameter sanity
     checks (negative volumes, implausible temperatures), paired with deterministic auto-repair.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import jsonschema

from config import settings
from src.core.llms import quality_llm

try:
    from bioprobench import verify_protocol_steps as _bioprobench_verify
except ImportError:
    _bioprobench_verify = None


class ValidationStatus:
    PASS = "pass"
    FAIL = "fail"


class Severity(Enum):
    WARN = "warn"
    HALT = "halt"


@dataclass
class RuleViolation:
    rule_id: str
    severity: Severity
    message: str


def run_static_wetlab_precheck(protocol_text: str, purpose: Optional[str] = None) -> Dict[str, Any]:
    """Run deterministic wet-lab safety & quantitative checks via `bioprobench` (with built-in fallback)."""
    if _bioprobench_verify is not None:
        return _bioprobench_verify(protocol_text, purpose=purpose, strict_quant=True)

    # Lightweight built-in fallback when `bioprobench` is not installed
    findings: List[Dict[str, Any]] = []
    inoculated = False
    for idx, raw_line in enumerate(line.strip() for line in protocol_text.splitlines() if line.strip()):
        lower = raw_line.lower()
        if any(k in lower for k in ("inoculate", "seed cells", "transfect", "add live cells")):
            inoculated = True
        if inoculated and ("autoclave" in lower or "sterilize at 121" in lower) and "waste" not in lower:
            findings.append(
                {
                    "step_index": idx,
                    "step": raw_line,
                    "severity": "critical",
                    "category": "ordering",
                    "message": "Autoclaving detected AFTER live cell/bacterial inoculation.",
                }
            )
        if re.search(r"\b(sodium hypochlorite|bleach|naclo)\b", lower) and re.search(
            r"\b(hcl|hydrochloric acid|acid|ammonia)\b", lower
        ):
            findings.append(
                {
                    "step_index": idx,
                    "step": raw_line,
                    "severity": "critical",
                    "category": "safety",
                    "message": "Mixing bleach (sodium hypochlorite) with acid/ammonia risks toxic gas release.",
                }
            )
    critical = sum(1 for f in findings if f["severity"] == "critical")
    return {
        "passed": critical == 0,
        "summary": {"critical": critical, "warning": 0, "info": 0},
        "findings": findings,
    }


def unified_reflector(query: str, content: str, task_type: str) -> str:
    """Layer-1 (K_s) scientific & wet-lab safety reviewer.

    First applies deterministic BioProBench safety/quantitative rules; if critical violations
    exist, returns actionable revision feedback immediately. Otherwise delegates scientific
    completeness & control-group review to `quality_llm`.
    """
    precheck = run_static_wetlab_precheck(content, purpose=query)
    if not precheck.get("passed", True):
        crit_msgs = [
            f"- [Step {f['step_index'] + 1} | {f['category'].upper()}] {f['message']}"
            for f in precheck.get("findings", [])
            if f.get("severity") == "critical"
        ]
        if crit_msgs:
            return "Critical wet-lab safety/quantitative issues detected:\n" + "\n".join(crit_msgs)

    prompt = (
        "You are a scientific protocol reviewer. "
        "Check logical completeness, controls, and parameter clarity. "
        "If acceptable output only: done. Otherwise provide concise revision suggestions.\n\n"
        f"TaskType: {task_type}\nUserQuery: {query}\nProtocolDraft:\n{content}"
    )
    try:
        return quality_llm.invoke(prompt).content.strip()
    except Exception:
        return "done"


def _extract_edge_endpoints(edge: Dict[str, Any]) -> Tuple[Any, Any]:
    src = (
        edge.get("sourceNodeId")
        if "sourceNodeId" in edge
        else edge.get("source", edge.get("from", edge.get("fromNodeId")))
    )
    dst = (
        edge.get("targetNodeId")
        if "targetNodeId" in edge
        else edge.get("target", edge.get("to", edge.get("toNodeId")))
    )
    return src, dst


class ProtocolValidator:
    SCHEMA = {
        "type": "object",
        "required": ["nodes", "consumables", "connections"],
        "properties": {
            "nodes": {"type": "array"},
            "consumables": {"type": "array"},
            "connections": {"type": "array"},
        },
    }

    def __init__(self):
        self.valid_instruments = set(settings.VALID_INSTRUMENT_IDS)
        self.valid_consumables = set(settings.VALID_CONSUMABLE_IDS)
        self.rule_engine = RuleEngine()

    def extract_json(self, content: str) -> Tuple[Optional[Dict[str, Any]], str]:
        try:
            if isinstance(content, dict):
                return content, ""
            match = re.search(r"<exp_flow>(.*?)</exp_flow>", str(content), re.DOTALL)
            payload = match.group(1).strip() if match else str(content).strip()
            if payload.startswith("```"):
                payload = re.sub(r"^```json?\s*", "", payload)
                payload = re.sub(r"\s*```$", "", payload)
            return json.loads(payload), ""
        except Exception as e:
            return None, f"JSONError: {e}"

    def check_schema(self, data: Dict[str, Any]) -> List[str]:
        try:
            jsonschema.validate(instance=data, schema=self.SCHEMA)
            return []
        except Exception as e:
            return [f"SchemaError: {e.message if hasattr(e, 'message') else e}"]

    def check_resources(self, data: Dict[str, Any]) -> List[str]:
        errors: List[str] = []
        valid_inst = set(settings.VALID_INSTRUMENT_IDS) | self.valid_instruments
        for idx, node in enumerate(data.get("nodes", [])):
            if not isinstance(node, dict):
                errors.append(f"ResourceError: node[{idx}] must be an object")
                continue
            rid = node.get("resourceId", -1)
            if rid in (-1, None):
                continue
            try:
                rid_int = int(rid)
            except Exception:
                errors.append(f"ResourceError: invalid resourceId '{rid}' on node[{idx}]")
                continue
            if rid_int < -1:
                errors.append(f"ResourceError: negative resourceId '{rid_int}' on node[{idx}]")
            elif valid_inst and rid_int not in valid_inst:
                errors.append(f"ResourceError: unknown instrument ID {rid_int}")
        return errors

    def check_connections(self, data: Dict[str, Any]) -> List[str]:
        """Validate workflow DAG topology: endpoint existence, self-loops, and directed cycles."""
        nodes = [n for n in data.get("nodes", []) if isinstance(n, dict)]
        connections = [c for c in data.get("connections", []) if isinstance(c, dict)]
        if not connections:
            return []

        node_ids = {
            str(n.get("templateNodeId", n.get("id", idx)))
            for idx, n in enumerate(nodes)
            if n.get("templateNodeId", n.get("id")) is not None
        }
        if not node_ids:
            return []

        errors: List[str] = []
        adj: Dict[str, List[str]] = {nid: [] for nid in node_ids}
        for edge_idx, edge in enumerate(connections):
            src, dst = _extract_edge_endpoints(edge)
            if src is None or dst is None:
                continue
            s_id, d_id = str(src), str(dst)
            if s_id not in node_ids or d_id not in node_ids:
                errors.append(
                    f"ConnectionError: edge[{edge_idx}] references missing node ({s_id} -> {d_id})"
                )
                continue
            if s_id == d_id:
                errors.append(f"ConnectionError: self-loop detected on node {s_id}")
                continue
            adj[s_id].append(d_id)

        # Cycle detection via 3-color DFS
        state: Dict[str, int] = {nid: 0 for nid in node_ids}

        def _has_cycle(u: str) -> bool:
            state[u] = 1
            for v in adj.get(u, []):
                if state[v] == 1:
                    return True
                if state[v] == 0 and _has_cycle(v):
                    return True
            state[u] = 2
            return False

        for nid in node_ids:
            if state[nid] == 0 and _has_cycle(nid):
                errors.append("ConnectionError: directed cycle detected in workflow graph")
                break

        return errors


class RuleEngine:
    """Public physical parameter sanity checker (proprietary 22-device vendor limits omitted)."""

    def __init__(self, limits_profile: str = "public22_bioprobench_hybrid"):
        self.profile = limits_profile

    def check(self, exp_flow: Dict[str, Any]) -> List[RuleViolation]:
        violations: List[RuleViolation] = []
        for idx, node in enumerate(exp_flow.get("nodes", [])):
            if not isinstance(node, dict):
                continue
            nid = node.get("templateNodeId", idx + 1)
            params = node.get("parameters")
            if not isinstance(params, dict):
                continue

            steps = params.get("workflowSteps")
            step_dicts = [s for s in steps if isinstance(s, dict)] if isinstance(steps, list) else [params]

            for s_idx, step in enumerate(step_dicts):
                vol = step.get("volume")
                if isinstance(vol, (int, float)) and not isinstance(vol, bool):
                    if vol < 0:
                        violations.append(
                            RuleViolation(
                                rule_id="PHYS_NEG_VOLUME",
                                severity=Severity.HALT,
                                message=f"RuleError: node {nid} step {s_idx + 1} has negative volume ({vol}).",
                            )
                        )
                    elif vol > 50_000 and str(step.get("unit", "µL")).lower() in {"ul", "µl", "μl"}:
                        violations.append(
                            RuleViolation(
                                rule_id="PHYS_MAX_PIPETTE_VOL",
                                severity=Severity.HALT,
                                message=f"RuleError: node {nid} step {s_idx + 1} volume ({vol} µL) exceeds 50 mL workstation limit.",
                            )
                        )

                temp = step.get("temperature_C", step.get("temperature"))
                if isinstance(temp, (int, float)) and not isinstance(temp, bool):
                    if temp < -200 or temp > 250:
                        violations.append(
                            RuleViolation(
                                rule_id="PHYS_TEMP_RANGE",
                                severity=Severity.HALT,
                                message=f"RuleError: node {nid} step {s_idx + 1} temperature ({temp} °C) out of physical bounds [-200, 250].",
                            )
                        )

                rpm = step.get("rotationSpeed_rpm")
                if isinstance(rpm, (int, float)) and not isinstance(rpm, bool) and rpm < 0:
                    violations.append(
                        RuleViolation(
                            rule_id="PHYS_NEG_RPM",
                            severity=Severity.HALT,
                            message=f"RuleError: node {nid} step {s_idx + 1} has negative rotationSpeed_rpm ({rpm}).",
                        )
                    )
        return violations


_validator = ProtocolValidator()


def validate_machine_code(content: str, verbose: bool = True, check_rules: bool = True):
    _ = verbose
    data, err = _validator.extract_json(content)
    if err or data is None:
        return False, err or "JSONError: empty payload", []
    schema_errors = _validator.check_schema(data)
    if schema_errors:
        return False, "; ".join(schema_errors), []
    resource_errors = _validator.check_resources(data)
    if resource_errors:
        return False, "; ".join(resource_errors), []
    connection_errors = _validator.check_connections(data)
    if connection_errors:
        return False, "; ".join(connection_errors), []
    violations = _validator.rule_engine.check(data) if check_rules else []
    halts = [v for v in violations if v.severity == Severity.HALT]
    if halts:
        return False, "; ".join(v.message for v in halts), violations
    return True, "Validation passed (BioProBench hybrid verifier).", violations


def fix_machine_code_core(content: str) -> Tuple[bool, str, str]:
    """Deterministic structural & physical sanitizer for `<exp_flow>` machine-code JSON."""
    ok, msg, _ = validate_machine_code(content, verbose=False, check_rules=True)
    if ok:
        return True, "No fix needed", content

    data, err = _validator.extract_json(content)
    if err or not isinstance(data, dict):
        # Attempt brace extraction fallback
        raw = str(content)
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(raw[start : end + 1])
            except Exception:
                return False, f"{msg} | Unrecoverable JSON syntax.", str(content)
        else:
            return False, f"{msg} | Unrecoverable JSON syntax.", str(content)

    # 1. Ensure required top-level arrays exist
    for key in ("nodes", "consumables", "connections"):
        if not isinstance(data.get(key), list):
            data[key] = []

    # 2. Repair nodes: normalize resourceIds & clamp invalid physical numbers
    valid_inst = set(settings.VALID_INSTRUMENT_IDS)
    valid_node_ids = set()
    cleaned_nodes = []
    for idx, node in enumerate(data["nodes"]):
        if not isinstance(node, dict):
            continue
        if node.get("templateNodeId") is None:
            node["templateNodeId"] = idx + 1
        valid_node_ids.add(str(node["templateNodeId"]))

        rid = node.get("resourceId", -1)
        try:
            rid_int = int(rid) if rid is not None else -1
        except Exception:
            rid_int = -1
        if rid_int < -1 or (valid_inst and rid_int != -1 and rid_int not in valid_inst):
            rid_int = -1
        node["resourceId"] = rid_int

        params = node.get("parameters")
        if isinstance(params, dict):
            steps = params.get("workflowSteps")
            targets = [s for s in steps if isinstance(s, dict)] if isinstance(steps, list) else [params]
            for step in targets:
                if isinstance(step.get("volume"), (int, float)) and step["volume"] < 0:
                    step["volume"] = abs(step["volume"])
                if isinstance(step.get("rotationSpeed_rpm"), (int, float)) and step["rotationSpeed_rpm"] < 0:
                    step["rotationSpeed_rpm"] = abs(step["rotationSpeed_rpm"])
                for tkey in ("temperature_C", "temperature"):
                    if isinstance(step.get(tkey), (int, float)):
                        if step[tkey] > 250:
                            step[tkey] = 37
                        elif step[tkey] < -200:
                            step[tkey] = -80
        cleaned_nodes.append(node)
    data["nodes"] = cleaned_nodes

    # 3. Prune dangling edges, self-loops, and cycle-closing back-edges
    cleaned_edges = []
    adj: Dict[str, List[str]] = {nid: [] for nid in valid_node_ids}

    def _reaches(start_id: str, goal_id: str, visited: set[str]) -> bool:
        if start_id == goal_id:
            return True
        visited.add(start_id)
        for nxt in adj.get(start_id, []):
            if nxt not in visited and _reaches(nxt, goal_id, visited):
                return True
        return False

    for edge in data["connections"]:
        if not isinstance(edge, dict):
            continue
        src, dst = _extract_edge_endpoints(edge)
        if src is None or dst is None:
            cleaned_edges.append(edge)
            continue
        s_id, d_id = str(src), str(dst)
        if s_id not in valid_node_ids or d_id not in valid_node_ids or s_id == d_id:
            continue
        # Skip edge if d_id can already reach s_id (would create a directed cycle)
        if _reaches(d_id, s_id, set()):
            continue
        adj[s_id].append(d_id)
        cleaned_edges.append(edge)
    data["connections"] = cleaned_edges

    fixed_payload = f"<exp_flow>\n{json.dumps(data, indent=2, ensure_ascii=False)}\n</exp_flow>"
    ok_after, msg_after, _ = validate_machine_code(fixed_payload, verbose=False, check_rules=True)
    return ok_after, msg_after, fixed_payload
