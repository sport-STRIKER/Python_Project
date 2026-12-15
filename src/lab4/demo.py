"""Create random local credentials or exercise the running HTTP release."""

import argparse
import json
import os
import secrets
import time
from pathlib import Path
from uuid import uuid4

import httpx

ASSIGNMENT = "lab1-python-core"


def init(path):
    tokens = {
        secrets.token_urlsafe(32): dict(
            role=role, subject_id=subject, assignment_id=assignment
        )
        for role, subject, assignment in [
            ("student", "demo-student", None),
            ("student", "other-student", None),
            ("teacher", "demo-teacher", ASSIGNMENT),
            ("teacher", "ml-teacher", "lab2-similarity"),
        ]
    }
    with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        json.dump({"tokens": tokens}, stream)


def demo(path, url, analyzer):
    tokens = json.loads(path.read_text())["tokens"]
    headers = {
        v["subject_id"]: {"Authorization": "Bearer " + k} for k, v in tokens.items()
    }
    ml = analyzer == "pair-ml"
    teacher = headers["ml-teacher" if ml else "demo-teacher"]
    student = headers["demo-student"]
    body = json.loads(Path("data/submissions.jsonl").read_text().splitlines()[0])
    body.pop("student_id")
    sid = body["submission_id"] = "demo-" + uuid4().hex
    if ml:
        body["assignment_id"] = "lab2-similarity"
        from .model import PairModel

        body["content"]["code"] = PairModel().reference.code_1
    with httpx.Client(base_url=url, timeout=30, trust_env=False) as c:
        c.get("/ready").raise_for_status()
        c.post("/submissions", json=body, headers=student).raise_for_status()
        job = (
            c.post(
                f"/submissions/{sid}/analysis",
                json={"analyzer_id": analyzer, "idempotency_key": sid},
                headers=student,
            )
            .raise_for_status()
            .json()["job"]
        )
        key = job["job_id"]
        for _ in range(400):
            job = (
                c.get("/jobs/" + key, headers=student).raise_for_status().json()["job"]
            )
            if job["status"] not in ("running", "queued"):
                break
            time.sleep(0.1)
        print(json.dumps(job))
        if job["status"] != "succeeded":
            raise RuntimeError("job did not succeed")
        link = "/reports/report-" + key
        view = c.get(link, headers=teacher).raise_for_status().json()
        print(json.dumps(view, ensure_ascii=False))
        if c.get(link, headers=headers["other-student"]).status_code != 404:
            raise RuntimeError("ACL failure")
        outcome = input(
            "Teacher outcome [no_issue/needs_clarification/policy_violation]: "
        )
        rationale = input("Teacher rationale: ")
        c.post(
            link + "/decisions",
            headers=teacher,
            json=dict(outcome=outcome, rationale=rationale),
        ).raise_for_status()
        print(c.get(link, headers=student).raise_for_status().json()["feedback"])
        print(c.get("/summary", headers=teacher).raise_for_status().json())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--analyzer", default="model-stub")
    args = parser.parse_args()
    path = Path(os.getenv("LAB4_AUTH", ".lab4-auth.json"))
    if args.init:
        init(path)
    else:
        demo(path, args.url, args.analyzer)
