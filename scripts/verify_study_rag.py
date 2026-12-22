#!/usr/bin/env python
"""StudyRAG Studio single-command deterministic verification: 7 gates, exit 0 only when all PASS."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SHOTS = ROOT / "docs" / "screenshots"


def _load(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
    except Exception:
        return default


def _png(path: Path) -> tuple[int, int]:
    b = path.read_bytes()
    return struct.unpack(">II", b[16:24])


def _junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    tcs = root.findall(".//testcase")
    total = len(tcs)
    fail = sum(1 for t in tcs if t.find("failure") is not None)
    err = sum(1 for t in tcs if t.find("error") is not None)
    skip = sum(1 for t in tcs if t.find("skipped") is not None)
    suite = root.find(".//testsuite")
    return {"total": total, "passed": total - fail - err - skip, "failed": fail, "errors": err, "skipped": skip,
            "time": float(suite.get("time", 0)) if suite is not None else 0.0,
            "new_j1": sum(1 for t in tcs if "test_production_j1" in (t.get("classname") or "")),
            "e2e": sum(1 for t in tcs if "test_ui_e2e" in (t.get("classname") or ""))}


def _run(cmd: list[str], timeout: int = 900):
    env = os.environ.copy(); env["PYTHONIOENCODING"] = "utf-8"
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return {"returncode": cp.returncode, "seconds": round(time.perf_counter() - t0, 1), "tail": ((cp.stdout or "")[-1200:] + (cp.stderr or "")[-500:])}


def gate1() -> tuple[bool, dict]:
    r = _run([sys.executable, "-m", "pytest", "-q", "-m", "not live and not e2e", "--junitxml=reports/junit_offline.xml"])
    st = _junit(REPORTS / "junit_offline.xml") if (REPORTS / "junit_offline.xml").exists() else {}
    pc = _run([sys.executable, "-m", "pip", "check"], timeout=120)
    baseline = st.get("total", 0) - st.get("new_j1", 0)
    ok = (r["returncode"] == 0 and st.get("failed", 1) == 0 and st.get("errors", 1) == 0 and st.get("skipped", 1) == 0
          and st.get("new_j1", 0) >= 25 and baseline == 350 and st.get("total", 0) >= 390 and pc["returncode"] == 0)
    return ok, {"returncode": r["returncode"], "seconds": r["seconds"], "stats": st, "baseline_tests": baseline,
                "new_j1_tests": st.get("new_j1", 0), "pip_check_rc": pc["returncode"]}


def gate2() -> tuple[bool, dict]:
    r = _run([sys.executable, "-m", "pytest", "-q", "-m", "e2e", "--junitxml=reports/junit_e2e.xml"])
    st = _junit(REPORTS / "junit_e2e.xml") if (REPORTS / "junit_e2e.xml").exists() else {}
    names = ["01_qa_workspace.png", "02_refusal_and_idempotency.png", "03_eval_dashboard.png", "04_audit_history.png"]
    sh = {}
    for n in names:
        p = SHOTS / n
        sh[n] = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0, "size": list(_png(p)) if p.exists() else None}
    shots_ok = all(v["exists"] and v["bytes"] > 10000 and v["size"] == [1440, 900] for v in sh.values())
    ok = r["returncode"] == 0 and st.get("total", 0) >= 8 and st.get("failed", 1) == 0 and st.get("errors", 1) == 0 and shots_ok
    return ok, {"returncode": r["returncode"], "seconds": r["seconds"], "stats": st, "screenshots": sh}


def gate3() -> tuple[bool, dict]:
    ev = _load(REPORTS / "live_rag_eval_report.json") or {}
    ra = ev.get("retrieval_ablation") or {}
    ge = ev.get("generation_eval") or {}
    fa = ev.get("failure_analysis") or ev.get("failure_cases") or []
    md = REPORTS / "live_rag_eval_report.md"
    ok = (ev.get("eval_mode") == "live" and ev.get("valid_samples", 0) >= 40 and all(x in ra for x in ("bm25", "vector", "hybrid"))
          and ge.get("answer_accuracy") is not None and ge.get("refusal_accuracy") is not None
          and len(fa) >= 5 and md.exists() and md.stat().st_size > 1000)
    return ok, {"eval_mode": ev.get("eval_mode"), "valid_samples": ev.get("valid_samples"), "has_retrieval": bool(ra),
                "answer_accuracy": ge.get("answer_accuracy"), "refusal_accuracy": ge.get("refusal_accuracy"),
                "failure_count": len(fa), "md_exists": md.exists()}


def gate4() -> tuple[bool, dict]:
    bad_suffix = {".py", ".md", ".txt", ".json", ".jsonl", ".csv", ".toml", ".html", ".yml", ".yaml", ".cfg", ".ini"}
    pattern = re.compile(r"(?<![A-Za-z0-9_-])" + "s" + r"k-[A-Za-z0-9_-]{16,}")
    hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file(): continue
        if any(part in p.parts for part in (".venv", ".git", ".dsh-pyenv", "__pycache__", ".pytest_cache", ".cache")): continue
        if p.suffix.lower() not in bad_suffix: continue
        try: text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: continue
        for i, line in enumerate(text.splitlines(), 1):
            if pattern.search(line): hits.append({"file": str(p.relative_to(ROOT)), "line": i})
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    need = [".env", ".venv", ".cache", "runtime_data", ".dsh-pyenv"]
    ig = {x: any(line.strip().strip("/") == x.strip("/") or line.strip() == x for line in gi.splitlines()) for x in need}
    ci = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=str(ROOT), capture_output=True).returncode == 0
    tracked = subprocess.run(["git", "ls-files", "--", ".env", ".dsh-pyenv"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip()
    ok = not hits and all(ig.values()) and ci and not tracked
    return ok, {"secret_hits": hits, "gitignore_ok": ig, "git_check_ignore_env": ci, "tracked_secret_paths": tracked}


def gate5() -> tuple[bool, dict]:
    p = ROOT / ".github" / "workflows" / "ci.yml"
    text = p.read_text(encoding="utf-8")
    try:
        import yaml
        obj = yaml.safe_load(text)
        valid = isinstance(obj, dict) and "jobs" in obj
    except Exception as exc:
        valid = False
    need = ['python -m pytest -q -m "not live and not e2e"', "python -m pytest -q -m e2e", "python -m pip check",
            "python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu"]
    missing = [x for x in need if x not in text]
    ok = valid and not missing
    return ok, {"yaml_valid": valid, "missing_tokens": missing, "path": ".github/workflows/ci.yml"}


def gate6() -> tuple[bool, dict]:
    static = ROOT / "app" / "static"
    files = list(static.glob("*")) if static.exists() else []
    html = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in files if p.is_file())
    forbidden = ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write("]
    found = [x for x in forbidden if x in html]
    textcontent = html.count("textContent")
    ok = bool(files) and not found and textcontent > 5 and "createTextNode" in html
    return ok, {"static_files": [p.name for p in files], "forbidden_found": found, "textContent_count": textcontent}


def build_summary(gates: list[dict]) -> dict:
    ev = _load(REPORTS / "live_rag_eval_report.json") or {}
    st_off = _junit(REPORTS / "junit_offline.xml") if (REPORTS / "junit_offline.xml").exists() else {}
    st_e2e = _junit(REPORTS / "junit_e2e.xml") if (REPORTS / "junit_e2e.xml").exists() else {}
    total = st_off.get("total", 0) + st_e2e.get("total", 0)
    passed = st_off.get("passed", 0) + st_e2e.get("passed", 0)
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project": "StudyRAG Studio", "version": "1.0.0",
        "overall_status": "PASS" if all(g["status"] == "PASS" for g in gates) else "FAIL",
        "gate_results": [{"id": g["id"], "name": g["name"], "status": g["status"]} for g in gates],
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "python_executable": sys.executable},
        "tests_total": total, "tests_passed": passed, "tests_failed": st_off.get("failed", 0) + st_e2e.get("failed", 0),
        "tests_skipped": st_off.get("skipped", 0) + st_e2e.get("skipped", 0),
        "baseline_tests_total": st_off.get("total", 0) - st_off.get("new_j1", 0),
        "baseline_tests_passed": st_off.get("passed", 0) - (st_off.get("new_j1", 0) if st_off.get("failed", 0) == 0 else 0),
        "new_j1_tests": st_off.get("new_j1", 0), "e2e_tests": st_e2e.get("total", 0),
        "offline_tests": st_off, "e2e": st_e2e,
        "eval_mode": ev.get("eval_mode"), "valid_samples": ev.get("valid_samples"),
        "retrieval_ablation": ev.get("retrieval_ablation"), "generation_eval": ev.get("generation_eval"),
        "failure_analysis_count": len(ev.get("failure_analysis") or []),
        "screenshots": ["docs/screenshots/01_qa_workspace.png", "docs/screenshots/02_refusal_and_idempotency.png", "docs/screenshots/03_eval_dashboard.png", "docs/screenshots/04_audit_history.png"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-heavy", action="store_true", help="dev only"); args = ap.parse_args()
    t0 = time.time(); gates = []
    def add(gid, name, res):
        ok, d = res; status = "PASS" if ok else "FAIL"; gates.append({"id": gid, "name": name, "status": status, "details": d})
        print(f"[{status}] {gid} {name}" + ("" if ok else " :: " + json.dumps(d, ensure_ascii=False)[:500]))
    print("=" * 70); print("StudyRAG Studio · 7-gate deterministic verification"); print("=" * 70)
    for gid, name, fn in [("G1", "350+ baseline + J1 persistence tests all green", gate1), ("G2", "Playwright UI E2E + 4 1440x900 screenshots", gate2), ("G3", "Real local Embedding + BM25 + Hybrid + DeepSeek Live report", gate3), ("G4", "Security scan (no hardcoded keys / .env ignored)", gate4), ("G5", "GitHub Actions workflow valid & consistent", gate5), ("G6", "Frontend XSS static self-check", gate6)]:
        try: add(gid, name, fn())
        except Exception as exc: add(gid, name, (False, {"exception": repr(exc)}))
    try:
        summary = build_summary(gates); summary["verify_duration_seconds"] = round(time.time() - t0, 1)
        (REPORTS / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (REPORTS / "verify_report.json").write_text(json.dumps({"generated_at": summary["generated_at"], "overall_status": summary["overall_status"], "gates": gates}, ensure_ascii=False, indent=2), encoding="utf-8")
        gates.append({"id": "G7", "name": "汇总全部实跑数字写入 reports/run_summary.json", "status": "PASS"})
        summary["gate_results"] = [{"id": g["id"], "name": g["name"], "status": g["status"]} for g in gates]
        summary["overall_status"] = "PASS" if all(g["status"] == "PASS" for g in gates) else "FAIL"
        (REPORTS / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            subprocess.run([sys.executable, str(ROOT / "scripts" / "build_readme.py")], cwd=str(ROOT), capture_output=True, timeout=60)
        except Exception:
            pass
    except Exception as exc:
        gates.append({"id": "G7", "name": "汇总 run_summary", "status": "FAIL", "details": {"exception": repr(exc)}}); print("[FAIL] G7", exc)
    all_pass = all(g["status"] == "PASS" for g in gates)
    print("-" * 70); print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}  gates_passed={sum(1 for g in gates if g['status']=='PASS')}/{len(gates)}  elapsed={time.time()-t0:.1f}s")
    print("run_summary:", str(REPORTS / "run_summary.json"))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())