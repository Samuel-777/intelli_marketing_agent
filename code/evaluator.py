import csv
import json
import os
from collections import Counter
from decimal import Decimal
from typing import Dict, List

from tools import DataTools


class Evaluator:
    def __init__(self, root: str):
        self.tools = DataTools(root)

    def evaluate_request(self, request: Dict, plan: Dict) -> Dict:
        findings: List[str] = []
        failures: List[str] = []
        total_score = 100

        if plan["case_id"] != request["case_id"]:
            failures.append("Case ID mismatch")
            total_score -= 25
        else:
            findings.append("case_id matches the scored request")

        for field in (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        ):
            try:
                value = plan[field]
                if not isinstance(value, list):
                    failures.append(field + " is not an array")
                    total_score -= 10
                else:
                    findings.append(field + " is an array")
            except Exception:
                failures.append(field + " is missing")
                total_score -= 10

        allocated = round(
            sum(
                (Decimal(str(row.get("allocation_usd", 0)))
                 for row in plan["allocations_json"]),
                start=Decimal("0"),
            ),
            2,
        )
        budget = Decimal(str(request["budget_usd"]))
        expected_unallocated = max(Decimal("0"), budget - allocated)
        if abs(Decimal(str(plan["unallocated_budget_usd"])) - expected_unallocated) > Decimal("0.01"):
            failures.append("Unallocated budget does not reconcile to allocations")
            total_score -= 15
        else:
            findings.append("allocations and unallocated budget reconcile")
        if allocated > budget + Decimal("0.01"):
            failures.append("Allocations exceed request budget")
            total_score -= 25
        else:
            findings.append("total allocation is within the request budget")

        scopes = {
            row["scope_id"]: row
            for row in self.tools.case_scopes(request["case_id"])
            if row.get("eligible")
        }
        for allocation in plan["allocations_json"]:
            scope_id = allocation["scope"]["scope_id"]
            if scope_id not in scopes:
                failures.append("Allocation uses ineligible or unknown scope " + scope_id)
                total_score -= 20
            else:
                findings.append(f"allocation uses eligible scope {scope_id}")
            scope_cap = scopes.get(scope_id, {}).get("max_spend_usd")
            if scope_cap is not None and Decimal(str(allocation["allocation_usd"])) > Decimal(str(scope_cap)) + Decimal("0.01"):
                failures.append("Allocation exceeds scope spend limit " + scope_id)
                total_score -= 20
            elif scope_cap is not None:
                findings.append(f"allocation is within scope spend limit for {scope_id}")

        source_ids = {row["source_id"] for row in plan["evidence_refs_json"]}
        if not source_ids:
            failures.append("No evidence references")
            total_score -= 10
        else:
            findings.append(f"{len(source_ids)} distinct evidence source(s) cited")

        return {
            "case_id": request["case_id"],
            "verdict": "pass" if not failures else "fail",
            "score": max(0, total_score),
            "findings": findings,
            "failures": failures,
        }

    def evaluate_run(self, requests: List[Dict], plans: Dict[str, Dict]) -> Dict:
        verdicts = []
        for request in requests:
            verdicts.append(
                self.evaluate_request(request, plans[request["case_id"]])
            )
        return {
            "verdicts": verdicts,
            "passed": sum(v["verdict"] == "pass" for v in verdicts),
            "failed": sum(v["verdict"] == "fail" for v in verdicts),
        }
