"""Playwright end-to-end UI regression for StudyRAG Studio (>=8 tests) + 4 1440x900 screenshots."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = Path(os.environ.get("STUDYRAG_SCREENSHOT_DIR", ROOT / "runtime_data" / "verification" / "screenshots"))
CORPUS_FILE = ROOT / "corpus" / "01_http_and_rest_contracts.md"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server(tmp_path_factory):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except Exception:
        pass
    tmp = tmp_path_factory.mktemp("ui_e2e")
    port = _free_port()
    env = os.environ.copy()
    env["STUDYRAG_STORAGE_DIR"] = str(tmp / "storage")
    env["STUDYRAG_EMBEDDING_BACKEND"] = "hash"  # deterministic offline test, not the BGE benchmark
    env["STUDYRAG_MODEL_CACHE"] = ""
    env["DEEPSEEK_API_KEY"] = ""  # force offline evidence-extraction LLM in UI tests
    env["PYTHONPATH"] = str(ROOT)
    log_path = tmp / "server.log"
    base = f"http://127.0.0.1:{port}"
    with log_path.open("w", encoding="utf-8") as logs:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(ROOT), env=env, stdout=logs, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("ui server exited: " + log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
                try:
                    response = httpx.get(base + "/api/documents", timeout=2)
                    if response.status_code == 200:
                        assert response.json()["stats"]["embedding_backend"] == "hash_deterministic_512"
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.3)
            else:
                raise RuntimeError("ui server not ready: " + log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
            yield base
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        b = None
        for ch in ("msedge", "chrome"):
            try: b = p.chromium.launch(channel=ch, headless=True); break
            except Exception: pass
        if b is None: b = p.chromium.launch(headless=True)
        yield b
        b.close()


@pytest.fixture()
def page(browser):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.set_default_timeout(120000)
    yield page
    ctx.close()


def _open(base, page):
    page.goto(base + "/", wait_until="domcontentloaded")
    page.wait_for_selector("#status-online")
    page.wait_for_function("window.__studyrag_ready === true")


def _ensure_docs(base, page):
    _open(base, page)
    if page.locator(".doc-card").count() == 0:
        page.click("#load-demo-btn")
        expect(page.locator(".doc-card")).to_have_count(8, timeout=180000)


def _ask(page, text):
    page.fill("#question-input", text)
    page.click("#ask-btn")
    expect(page.locator(".bubble.assistant").last).to_be_visible(timeout=120000)
    return page.locator(".bubble.assistant").last


@pytest.mark.e2e
def test_ui_load_demo_three_column_layout_and_01_screenshot(live_server, page):
    _open(live_server, page)
    page.click("#load-demo-btn")
    expect(page.locator(".doc-card")).to_have_count(8, timeout=180000)
    expect(page.locator("#stat-docs")).to_contain_text("文档 8")
    assert page.locator(".qa-layout .panel").count() == 3
    assert page.locator("#dropzone").is_visible() and page.locator("#evidence-list").is_visible()
    # first real Q&A with clickable citation -> evidence highlight
    page.locator(".sample-q").first.click()
    expect(page.locator(".bubble.assistant").last).to_contain_text("409", timeout=120000)
    cite = page.locator(".bubble.assistant .cite").last
    assert cite.count() > 0
    cite.click()
    expect(page.locator("#evidence-list .evidence.highlight")).to_have_count(1, timeout=5000)
    SHOTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(SHOTS / "01_qa_workspace.png"))
    assert (SHOTS / "01_qa_workspace.png").stat().st_size > 10000


@pytest.mark.e2e
def test_ui_citation_click_scrolls_and_highlights_evidence(live_server, page):
    _ensure_docs(live_server, page)
    page.locator(".sample-q").first.click()
    expect(page.locator(".bubble.assistant").last).to_contain_text("409", timeout=120000)
    page.locator(".bubble.assistant .cite").first.click()
    expect(page.locator("#evidence-list .evidence.highlight")).to_have_count(1, timeout=5000)


@pytest.mark.e2e
def test_ui_refusal_and_idempotency_screenshot_02(live_server, page):
    _ensure_docs(live_server, page)
    page.set_input_files("#file-input", str(CORPUS_FILE))
    expect(page.locator("#toastbox")).to_contain_text("幂等跳过", timeout=10000)
    page.fill("#minscore", "0.99")
    page.fill("#question-input", "今天上海的天气怎么样？")
    page.click("#ask-btn")
    expect(page.locator(".bubble.assistant > .refusal-badge").last).to_contain_text("证据不足 · 安全拒答", timeout=120000)
    page.screenshot(path=str(SHOTS / "02_refusal_and_idempotency.png"))
    assert (SHOTS / "02_refusal_and_idempotency.png").stat().st_size > 10000


@pytest.mark.e2e
def test_ui_duplicate_upload_shows_idempotent_toast(live_server, page):
    _ensure_docs(live_server, page)
    page.set_input_files("#file-input", str(CORPUS_FILE))
    expect(page.locator("#toastbox")).to_contain_text("幂等跳过", timeout=10000)


@pytest.mark.e2e
def test_ui_eval_dashboard_renders_real_charts_screenshot_03(live_server, page):
    _open(live_server, page)
    page.click("#nav-eval")
    expect(page.locator("#eval-mode-badge")).to_contain_text("live", timeout=10000)
    expect(page.locator("#recall-chart svg")).to_have_count(1, timeout=10000)
    expect(page.locator("#mrr-chart svg")).to_have_count(1, timeout=10000)
    expect(page.locator("#eval-kpis .kpi")).to_have_count(6, timeout=10000)
    assert "Hybrid" in page.locator("#eval-kpis").inner_text()
    page.screenshot(path=str(SHOTS / "03_eval_dashboard.png"))
    assert (SHOTS / "03_eval_dashboard.png").stat().st_size > 10000


@pytest.mark.e2e
def test_ui_eval_dashboard_failure_table(live_server, page):
    _open(live_server, page); page.click("#nav-eval")
    expect(page.locator("#eval-mode-badge")).to_contain_text("live", timeout=10000)
    expect(page.locator("#failure-table tbody tr")).to_have_count(5, timeout=10000)
    assert "RQ-017" in page.locator("#failure-table").inner_text()


@pytest.mark.e2e
def test_ui_audit_history_renders_screenshot_04(live_server, page):
    _open(live_server, page); page.click("#nav-audit")
    page.wait_for_timeout(500)
    assert page.locator("#audit-table tbody tr").count() >= 1
    assert "X-Request-ID" in page.locator("#audit-table thead").inner_text()
    page.screenshot(path=str(SHOTS / "04_audit_history.png"))
    assert (SHOTS / "04_audit_history.png").stat().st_size > 10000


@pytest.mark.e2e
def test_ui_audit_filter_and_refresh(live_server, page):
    _open(live_server, page); page.click("#nav-audit")
    page.select_option("#audit-filter", "succeeded")
    page.click("#audit-refresh")
    page.wait_for_timeout(300)
    assert page.locator("#audit-table tbody tr").count() >= 1
    assert "成功" in page.locator("#audit-table").inner_text()


@pytest.mark.e2e
def test_ui_document_chunk_preview_drawer(live_server, page):
    _ensure_docs(live_server, page)
    page.locator(".doc-card button").first.click()
    expect(page.locator("#chunk-drawer")).to_be_visible(timeout=5000)
    expect(page.locator("#drawer-body .chunkbox").first).to_be_visible(timeout=5000)


@pytest.mark.e2e
def test_ui_no_page_errors_across_tabs(live_server, page):
    errs = []
    page.on("pageerror", lambda e: errs.append(str(e)))
    _open(live_server, page)
    for nav in ("#nav-eval", "#nav-audit", "#nav-qa"):
        page.click(nav); page.wait_for_timeout(200)
    assert errs == []
    assert page.evaluate("window.__studyrag_ready") is True

@pytest.mark.e2e
def test_historical_citation_restores_its_own_evidence(live_server, page):
    _ensure_docs(live_server, page)
    page.get_by_role("button", name="BM25", exact=True).click()

    def ask_and_get_first_citation(question):
        page.locator("#question-input").fill(question)
        with page.expect_response(
            lambda r: r.url.endswith("/api/query/hybrid") and r.request.method == "POST"
        ) as received:
            page.locator("#ask-btn").click()
        response = received.value
        assert response.ok
        result = response.json()
        assert not result["refused"]
        citation = result["citations"][0]
        bubble = page.locator(".bubble.assistant").filter(has_text=result["request_id"])
        cite = bubble.locator(f'.cite[data-marker="{citation["markers"][0]}"]').first
        expect(cite).to_be_visible()
        return cite, citation["chunk_ids"][0]

    first, http_chunk = ask_and_get_first_citation("HTTP 409 Conflict 表示什么？")
    second, sql_chunk = ask_and_get_first_citation("SQLite WAL checkpoint 是什么？")
    assert http_chunk != sql_chunk
    for control, chunk in [(first, http_chunk), (second, sql_chunk)]:
        control.click()
        expect(page.locator("#evidence-list .highlight")).to_have_attribute("data-chunk-id", chunk)


@pytest.mark.e2e
def test_offline_demo_default_refuses_unsupported_questions(live_server, page):
    _ensure_docs(live_server, page)
    expect(page.locator("#minscore")).to_have_value("0")
    # Confirm the default still answers relevant preset prompts. In particular
    # the idempotency source isn't always rank 1 with the offline hash encoder.
    for question, expected in (
        ("HTTP 409 Conflict 表示什么？", "状态冲突"),
        ("同一个写请求被重复发送也不会多产生数据，这种性质叫什么？", "幂等"),
        ("SQLite 的 WAL 模式让读写怎样互不阻塞？", "WAL"),
    ):
        with page.expect_response(
            lambda r: r.url.endswith("/api/query/hybrid") and r.request.method == "POST"
        ) as received:
            page.get_by_role("button", name=question, exact=True).click()
        result = received.value.json()
        assert not result["refused"] and expected in result["answer"]
        assert result["citations"]
    for question in ("今天上海的天气怎么样？", "猎户座星云距离地球几光年？"):
        page.locator("#question-input").fill(question)
        with page.expect_response(
            lambda r: r.url.endswith("/api/query/hybrid") and r.request.method == "POST"
        ) as received:
            page.locator("#ask-btn").click()
        result = received.value.json()
        assert result["refused"] is True, (question, result["answer"])
        assert not result["citations"]
        expect(page.locator(".assistant").filter(has_text=result["request_id"])).to_contain_text("证据不足")
