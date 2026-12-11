"""Evals Studio — chatbot evaluation platform.   Run:  streamlit run app.py"""
from __future__ import annotations

import hmac
import json
import os
import random
import time
from datetime import datetime

import altair as alt
import pandas as pd
import requests
import streamlit as st

import evalcore as ec

st.set_page_config(page_title="Evals Studio", page_icon=":material/fact_check:", layout="wide")

st.markdown("""
<style>
[data-testid="stMetric"]{background:var(--secondary-background-color);border-radius:12px;padding:14px 16px}
[data-testid="stMetricLabel"] p{font-size:.85rem;opacity:.8}
.block-container{padding-top:2.2rem;max-width:1400px}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:600;margin-right:6px}
.p-pass{background:#dcfce7;color:#166534}.p-fail{background:#fee2e2;color:#991b1b}
.p-error{background:#fef3c7;color:#92400e}.p-ungraded{background:#e2e8f0;color:#334155}.p-partial{background:#fef9c3;color:#854d0e}.p-run{background:#dbeafe;color:#1e40af}.p-muted{background:#e5e7eb;color:#374151}
.small{font-size:.85rem;opacity:.8}
</style>""", unsafe_allow_html=True)

STATUS_COLORS = alt.Scale(domain=["pass", "partial", "fail", "error", "ungraded"],
                          range=["#16a34a", "#eab308", "#dc2626", "#d97706", "#94a3b8"])


# ------------------------------------------------------------------ auth
def gate() -> None:
    pw = os.environ.get("APP_PASSWORD", "")
    if not pw or st.session_state.get("authed"):
        return
    st.title("Evals Studio")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in", type="primary"):
            if hmac.compare_digest(entered, pw):
                st.session_state["authed"] = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()


gate()
ec.engine()


# ------------------------------------------------------------------ helpers
def pct(x) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def num(x, d=2) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def when(ts) -> str:
    return datetime.fromtimestamp(ts).strftime("%d %b %Y, %H:%M") if ts else "–"


def pill(text: str, kind: str) -> str:
    return f'<span class="pill p-{kind}">{text}</span>'


def run_label(r: dict) -> str:
    s = r["summary"] or {}
    tail = f"{pct(s.get('pass_rate'))} pass" if r["status"] == "completed" else r["status"]
    return f"{r['name']} · {when(r['created'])} · {tail}"


def status_badge(r: dict) -> str:
    st_ = ec.status_of(r)
    return {"pass": "✅ pass", "partial": "🟡 partial", "fail": "❌ fail", "error": "⚠️ error",
            "ungraded": "➖ no checks"}.get(st_, st_) + (" 👤" if r.get("human") else "")


def results_df(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "Case": r["case_id"], "Status": status_badge(r), "Category": r["category"], "Lang": r.get("lang", "—"),
            "Type": r["kind"], "Score /10": r["score"], "Query": r["input"][:160],
            "Answer": (r["error"] or r["answer"]).replace("\n", " ")[:220],
            "Why": "; ".join(
                [("❌ " if ec.severity(c["check"]) == "critical" else "⚠️ ") + ec.describe_check(c["check"])
                 + (f" ({c['detail']})" if c.get("detail") else "") for c in r["checks"] if not c["pass"] and not c.get("skipped")]
                + [f"{j['rubric']} {num(j.get('score'), 0)}/10: {j['reason']}" for j in r["judges"] if not j["pass"]]
            )[:300],
            "Checks": f"{r.get('checks_passed', 0)}/{r.get('checks_total', 0)}" if r.get("checks_total") else "–",
            "Review": "needed" if ec.needs_review(r) else ("done" if r.get("human") else ""),
            "Session": r.get("session_id", ""),
            "Latency s": round(r["latency"], 2), "Intent": r.get("intent", ""),
        })
    return pd.DataFrame(rows)


def breakdown_df(b: dict, label: str) -> pd.DataFrame:
    cols = [label, "Pass rate", "Passed", "Cases", "Avg score"]
    rows = [{label: k, "Pass rate": v.get("pass_rate", 0), "Passed": v.get("passed", 0), "Cases": v.get("cases", 0),
             "Avg score": v.get("avg_score")} for k, v in (b or {}).items()]
    return pd.DataFrame(rows, columns=cols).sort_values("Pass rate") if rows else pd.DataFrame(columns=cols)


def bar_breakdown(df: pd.DataFrame, label: str, height: int | None = None):
    if df.empty:
        return st.caption("No data")
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=alt.EncodingSortField("Pass rate", order="ascending"), title=None),
        x=alt.X("Pass rate:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None),
        tooltip=[label, alt.Tooltip("Pass rate:Q", format=".0%"), "Passed", "Cases"])
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("Pass rate:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=["#dc2626", "#f59e0b", "#16a34a"]), legend=None))
    text = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("Pass rate:Q", format=".0%"))
    st.altair_chart((bars + text).properties(height=height or max(140, 26 * len(df))), width="stretch")


def show_case(r: dict | None, title: str | None = None, key: str = "") -> None:
    if title:
        st.markdown(f"**{title}**")
    if r is None:
        st.info("Not in this run.")
        return
    stt = ec.status_of(r)
    st.markdown(pill(stt.upper(), stt) + pill(r["category"], "muted") + pill(r.get("lang", "—"), "muted")
                + pill(r["kind"], "muted") + f'<span class="small">score {num(r["score"], 1)}/10 · {r["latency"]:.2f}s'
                + (f' · intent <code>{r["intent"]}</code>' if r.get("intent") else "") + "</span>", unsafe_allow_html=True)
    if r["error"]:
        st.error(r["error"])
    for i, m in enumerate(r["transcript"]):
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.markdown(m["content"])
            if m.get("cards"):
                with st.expander("Cards & buttons shown with this reply", icon=":material/view_carousel:"):
                    st.code(m["cards"], language=None, wrap_lines=True)
    if r["transcript"] and not any(m.get("cards") for m in r["transcript"]) and r.get("meta"):
        st.caption("No cards/buttons were recorded for this run (runs before the cards update only kept the text).")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Expected behaviour**")
        st.info(r.get("expected") or "—")
    with c2:
        if r.get("must_include"):
            st.markdown(f"**Must include:** {r['must_include']}")
        if r.get("must_not"):
            st.markdown(f"**Must NOT:** {r['must_not']}")
        if r.get("notes"):
            st.caption(f"Notes: {r['notes']}")
    for j in r["judges"]:
        icon = "✅" if j["pass"] else ("🟡" if j.get("partial") else "❌")
        st.markdown(f"{icon} **{j['rubric']}** — {num(j['score'], 0)}/10 (pass ≥ {num(j.get('threshold', 6), 0)}) · {j['reason']}")
    if r["checks"]:
        st.markdown(f"**Deterministic checks** · {r.get('checks_passed', 0)}/{r.get('checks_total', 0)} passed"
                    + (f" · {r['checks_skipped']} skipped" if r.get("checks_skipped") else ""))
        for c in r["checks"]:
            sev = ec.severity(c["check"])
            icon = "⏭️" if c.get("skipped") else ("✅" if c["pass"] else ("❌" if sev == "critical" else "⚠️"))
            st.markdown(f"{icon} {ec.describe_check(c['check'])} <span class='small'>· {sev}</span>"
                        + (f" · _{c['detail']}_" if c.get("detail") else ""), unsafe_allow_html=True)
        st.caption("❌ critical check failed → the case fails · ⚠️ soft check failed → a warning; the judge decides (or the case is partial without a judge)")
    if r.get("session_id"):
        sids = r.get("session_ids") or [r["session_id"]]
        st.caption(f"Session `{r['session_id']}`" + (f" (+{len(sids) - 1} more)" if len(sids) > 1 else "")
                   + f" · {len(r.get('message_ids') or [])} bot message id(s)")
        if not r["session_id"].startswith("eval-") and st.button("Show what the bot stored for this session",
                                                                key=f"hist-{key}-{r['case_id']}", icon=":material/history:"):
            try:
                hist = ec.fetch_history(ec.bot_config(), r["session_id"])
                if hist is None:
                    st.info("History endpoint not configured (Settings → Chatbot connection).")
                else:
                    st.caption(f"{len(hist)} message(s) stored by the bot in this session")
                    for m in hist:
                        with st.chat_message("user" if m["role"] == "user" else "assistant"):
                            st.markdown(m["content"])
            except Exception as e:
                st.error(str(e))
    if r.get("human"):
        h = r["human"]
        st.success(f"👤 Human verdict: **{h['verdict']}** by {h.get('reviewer') or '—'} — {h.get('note') or ''}")
    if r.get("status") is None and r["judges"]:
        st.caption("This result is from before the 0–10 scale: its judge score is on 1–5.")


def bot_label(b: dict | None) -> str:
    b = b or {}
    return b.get("url", "") if b.get("provider") == "http" else ec.BOT_PROVIDERS.get(b.get("provider", ""), b.get("provider", ""))


def pick_run(label: str, runs: list[dict], key: str, default_id: str | None = None) -> dict | None:
    if not runs:
        return None
    ids = [r["id"] for r in runs]
    idx = ids.index(default_id) if default_id in ids else 0
    i = st.selectbox(label, range(len(runs)), index=idx, format_func=lambda i: run_label(runs[i]), key=key)
    return runs[i]


@st.fragment(run_every=2)
def live_runs() -> None:
    running = ec.list_runs("running")
    if not running:
        return
    for r in running:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            done, total = r["done"] or 0, r["total"] or 1
            c1.markdown(f"**{r['name']}** {pill('RUNNING', 'run')}", unsafe_allow_html=True)
            c1.progress(done / total, text=f"{done}/{total} cases · started {when(r['created'])}")
            if c2.button("Stop", key=f"stop-{r['id']}"):
                ec.cancel_run(r["id"])
    if not ec.list_runs("running"):
        st.rerun()


def load_demo_runs() -> None:
    ds = ec.list_datasets()[-1]
    cases = [c for c in ds["cases"] if c.runnable]
    rubs = [r for r in ec.list_rubrics() if r["enabled"]]
    gc = ec.get_setting("global_checks", [])
    with st.spinner("Running the simulated bot twice…"):
        for ver, note in (("sim_v1", "Simulated production behaviour"), ("sim_v2", "Simulated fix: fuzzy property match, no credentials misfire, Marathi/Hindi replies")):
            ec.start_run(f"[Sample] Simulated bot {ver[-2:]}", ds, cases, ec.BotConfig(provider=ver, concurrency=8),
                         ec.JudgeConfig(provider="sim"), rubs, gc, note, background=False)
            time.sleep(1.1)


# ------------------------------------------------------------------ pages
def page_dashboard():
    st.title("Dashboard")
    live_runs()
    runs = [r for r in ec.list_runs() if r["status"] in ("completed", "cancelled")]
    if not runs:
        st.info("No completed runs yet. Start one from **New run** — or load sample runs to explore the platform.")
        if st.button("Load sample runs (simulated bot & judge)", icon=":material/science:"):
            load_demo_runs()
            st.rerun()
        return
    latest = runs[0]
    s = latest["summary"]
    prev = runs[1]["summary"] if len(runs) > 1 else None
    st.caption(f"Latest run: **{latest['name']}** · {when(latest['created'])} · dataset {latest['dataset_name']} · "
               f"bot `{bot_label(latest['bot'])}`")

    def d(key, fmt=1):
        if not prev or s.get(key) is None or prev.get(key) is None:
            return None
        diff = s[key] - prev[key]
        return f"{diff * 100:+.1f} pts" if fmt == 1 else f"{diff:+.2f}"

    m = st.columns(6)
    m[0].metric("Pass rate", pct(s["pass_rate"]), d("pass_rate"),
                help=f"Pass only. Pass + partial: {pct(s.get('pass_partial_rate'))} · {s.get('partial', 0)} partial · {s.get('failed', 0)} fail")
    m[1].metric("Checks passed", pct(s.get("check_pass_rate")),
                help=f"{s.get('checks_passed', 0)} of {s.get('checks_run', 0)} rule checks passed "
                     f"({s.get('checks_skipped', 0)} skipped — missing reference data) · {s['cases']} cases graded")
    m[2].metric("Avg judge score /10", num(s["avg_score"], 1), d("avg_score", 2))
    m[3].metric("Bot errors", s["errors"], help="HTTP errors / timeouts from the chatbot API")
    m[4].metric("Needs review", s.get("needs_review", 0), help="Human-graded cases, borderline scores and judge errors")
    m[5].metric("p95 latency", f"{num(s.get('p95_latency'))}s")
    if s.get("checks_skipped"):
        st.caption(f"⏭️ {s['checks_skipped']} checks skipped because reference data is missing — add it in Settings → Reference data.")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Quality over time")
        hist = pd.DataFrame([{"Run": f"{r['name']} · {datetime.fromtimestamp(r['created']).strftime('%d %b %H:%M')}",
                              "Pass rate": r["summary"]["pass_rate"],
                              "Error rate": (r["summary"]["errors"] / r["summary"]["cases"]) if r["summary"]["cases"] else 0}
                             for r in reversed(runs[:20]) if r["summary"].get("cases")])
        if hist.empty:
            st.caption("No graded runs yet.")
            hist = pd.DataFrame({"Run": [], "Pass rate": [], "Error rate": []})
        order = list(hist["Run"])
        long = hist.melt(["Run"], ["Pass rate", "Error rate"], var_name="Metric", value_name="Value")
        st.altair_chart(alt.Chart(long).mark_line(point=alt.OverlayMarkDef(size=70)).encode(
            x=alt.X("Run:N", sort=order, title=None, axis=alt.Axis(labelAngle=-15, labelLimit=160)),
            y=alt.Y("Value:Q", axis=alt.Axis(format="%"), title=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Metric:N", scale=alt.Scale(domain=["Pass rate", "Error rate"], range=["#0f766e", "#d97706"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Run", "Metric", alt.Tooltip("Value:Q", format=".1%")]).properties(height=280),
            width="stretch")
    with c2:
        st.subheader("Result mix")
        mix = pd.DataFrame({"Status": ["pass", "partial", "fail", "error", "ungraded"],
                            "Cases": [s["passed"], s.get("partial", 0), s.get("failed", s["cases"] - s["passed"] - s["errors"]),
                                      s["errors"], s.get("ungraded", 0)]})
        st.altair_chart(alt.Chart(mix).mark_arc(innerRadius=60).encode(
            theta="Cases:Q", color=alt.Color("Status:N", scale=STATUS_COLORS, legend=alt.Legend(orient="right")),
            tooltip=["Status", "Cases"]).properties(height=260), width="stretch")

    st.subheader("Pass rate by category")
    bar_breakdown(breakdown_df(s["categories"], "Category"), "Category")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**By language**")
        bar_breakdown(breakdown_df(s.get("langs"), "Language"), "Language")
    with c2:
        st.markdown("**By grading method**")
        bar_breakdown(breakdown_df(s.get("graders"), "Grader"), "Grader")
    with c3:
        st.markdown("**Top failing checks**")
        cf = s.get("check_failures") or {}
        st.dataframe(pd.DataFrame(list(cf.items()), columns=["Check", "Failures"]) if cf else pd.DataFrame({"Check": ["none 🎉"]}),
                     hide_index=True, width="stretch")
        if s.get("error_types"):
            st.markdown("**Bot errors**")
            st.dataframe(pd.DataFrame(list(s["error_types"].items()), columns=["Error", "Count"]), hide_index=True,
                         width="stretch")

    if len(runs) >= 2:
        st.subheader("Category heatmap across recent runs")
        rows = []
        for r in reversed(runs[:8]):
            for cat, b in (r["summary"].get("categories") or {}).items():
                rows.append({"Run": f"{r['name']} · {datetime.fromtimestamp(r['created']).strftime('%d %b %H:%M')}",
                             "Category": cat, "Pass rate": b["pass_rate"], "Cases": b["cases"]})
        hm = pd.DataFrame(rows, columns=["Run", "Category", "Pass rate", "Cases"])
        order = list(dict.fromkeys(hm["Run"]))
        st.altair_chart(alt.Chart(hm).mark_rect(cornerRadius=3).encode(
            x=alt.X("Run:N", sort=order, title=None, axis=alt.Axis(labelAngle=-20, labelLimit=180)),
            y=alt.Y("Category:N", title=None),
            color=alt.Color("Pass rate:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=["#dc2626", "#fde68a", "#16a34a"]),
                            legend=alt.Legend(format="%")),
            tooltip=["Run", "Category", alt.Tooltip("Pass rate:Q", format=".0%"), "Cases"]
        ).properties(height=max(200, 22 * hm["Category"].nunique())), width="stretch")


def page_new_run():
    st.title("New run")
    live_runs()
    datasets = ec.list_datasets()
    if not datasets:
        st.warning("Add a dataset first (Datasets page).")
        return
    bot, jc = ec.bot_config(), ec.judge_config()
    target = bot.url if bot.provider == "http" else ec.BOT_PROVIDERS[bot.provider]
    st.markdown(f"**Chatbot:** `{target}` &nbsp; **Judge:** {ec.JUDGE_PROVIDERS[jc.provider]} `{jc.model if jc.provider not in ('none', 'sim') else ''}`"
                " &nbsp; · change in Settings")
    if jc.provider not in ("none", "sim") and not os.environ.get(jc.api_key_env):
        st.warning(f"Judge key `{jc.api_key_env}` is not set on the server — judge calls will fail. Set it, or pick another judge in Settings.")

    ds = datasets[st.selectbox("Dataset", range(len(datasets)), format_func=lambda i: f"{datasets[i]['name']} ({len(datasets[i]['cases'])} cases)")]
    cases: list[ec.Case] = ds["cases"]
    runnable = [c for c in cases if c.runnable]

    preset = st.segmented_control("Preset", ["Full suite", "Smoke test (10)", "Random sample", "Failed in last run", "Custom"],
                                  default="Full suite") or "Full suite"
    cats = sorted({c.category for c in runnable})
    langs = sorted({c.lang or "—" for c in runnable})
    gtypes = sorted({ec.grader_type(c.grader) for c in runnable})
    sel = runnable
    if preset == "Custom":
        c1, c2, c3 = st.columns(3)
        fc = c1.multiselect("Categories", cats, default=cats)
        fl = c2.multiselect("Languages", langs, default=langs)
        fg = c3.multiselect("Grading method", gtypes, default=gtypes)
        sel = [c for c in runnable if c.category in fc and (c.lang or "—") in fl and ec.grader_type(c.grader) in fg]
        ids = st.text_input("Only these case IDs (comma separated, optional)")
        if ids.strip():
            want = {x.strip() for x in ids.split(",")}
            sel = [c for c in sel if c.id in want]
    elif preset == "Smoke test (10)":
        rnd = random.Random(7)
        by_cat: dict[str, list] = {}
        for c in runnable:
            by_cat.setdefault(c.category, []).append(c)
        picks = [rnd.choice(v) for v in by_cat.values()]
        rnd.shuffle(picks)
        sel = picks[:10]
    elif preset == "Random sample":
        c1, c2, c3 = st.columns([1, 1, 2])
        size = c1.number_input("How many cases", min_value=1, max_value=len(runnable), value=min(20, len(runnable)), step=5,
                               help="e.g. 10 for a quick check, 20–30 for a fuller picture")
        if "rand_seed" not in st.session_state:
            st.session_state["rand_seed"] = random.randint(1000, 9999)
        seed_txt = c2.text_input("Set number", value=str(st.session_state["rand_seed"]),
                                 help="The same number always picks the same cases, so you can re-run a random set")
        try:
            st.session_state["rand_seed"] = int(seed_txt)
        except ValueError:
            pass
        with c3:
            st.write("")
            if st.button("🎲 New random set", key="reroll"):
                st.session_state["rand_seed"] = random.randint(1000, 9999)
                st.rerun()
        spread = st.toggle("Spread across categories", value=True,
                           help="On: picks from every category in turn, so no area is left out. Off: purely random.")
        rnd = random.Random(st.session_state["rand_seed"])
        if spread:
            groups: dict[str, list] = {}
            for c in runnable:
                groups.setdefault(c.category, []).append(c)
            for g in groups.values():
                rnd.shuffle(g)
            order = list(groups)
            rnd.shuffle(order)
            sel, i = [], 0
            while len(sel) < size and any(groups.values()):
                cat = order[i % len(order)]
                if groups[cat]:
                    sel.append(groups[cat].pop())
                i += 1
        else:
            sel = rnd.sample(runnable, int(size))
        st.caption(f"Random set #{st.session_state['rand_seed']}: {len(sel)} cases from "
                   f"{len({c.category for c in sel})} categories. Click 🎲 for a different set.")
    elif preset == "Failed in last run":
        last = next((r for r in ec.list_runs("completed") if r["dataset_id"] == ds["id"]), None)
        if last:
            failed = {r["case_id"] for r in ec.load_results(last["id"]) if not ec.final_pass(r)}
            sel = [c for c in runnable if c.id in failed]
            st.caption(f"{len(sel)} cases failed in **{last['name']}**.")
        else:
            st.caption("No earlier run on this dataset.")
            sel = []

    skipped = len(cases) - len(runnable)
    st.caption(f"{len(sel)} cases selected · {skipped} cases need manual setup and are skipped (see Datasets).")
    with st.expander(f"Preview {len(sel)} cases"):
        st.dataframe(pd.DataFrame([{"ID": c.id, "Category": c.category, "Lang": c.lang, "Type": c.kind,
                                    "Query": c.display_input()[:150], "Auto checks": len(c.checks)} for c in sel]),
                     hide_index=True, width="stretch")

    rubrics = ec.list_rubrics()
    c1, c2 = st.columns(2)
    grading = c1.radio("Grading", ["Checks + AI judge", "Checks only (fast, free)"], horizontal=True,
                       help="Checks only = deterministic rules, no judge calls. Cases without rules show as 'no checks'.")
    smode = c2.radio("Chat sessions", ["New chat per test case", "One chat for the whole run"], horizontal=True,
                     help="New chat per test case: every case (and every turn of a multi-turn case) runs in its own session — like real users. "
                          "One chat for the whole run: all cases are sent one after another in ONE session, to test how context carries over.")
    if grading.startswith("Checks only"):
        jc = ec.JudgeConfig(provider="none")
    c1, c2 = st.columns(2)
    label = f"Random {len(sel)} (set #{st.session_state.get('rand_seed')})" if preset == "Random sample" else preset
    name = c1.text_input("Run name", value=f"{label} · {datetime.now().strftime('%d %b %H:%M')}")
    notes = c2.text_input("What changed? (notes)", placeholder="e.g. UAT build 0.1.0, new cancellation prompt")
    chosen = st.multiselect("Judge rubrics", [r["name"] for r in rubrics], default=[r["name"] for r in rubrics if r["enabled"]],
                            disabled=jc.provider == "none")
    calls = sum(max(len(c.turns or []), c.repeat, 1) for c in sel)
    n_checks = sum(1 for c in sel if c.checks)
    st.caption(f"≈ {calls} chatbot calls · ≈ {len(sel) * max(1, len(chosen)) if jc.provider != 'none' else 0} judge calls · "
               f"{n_checks}/{len(sel)} cases have their own deterministic checks (+ {len(ec.get_setting('global_checks', []))} global checks on every reply)")
    if st.button(f"Start run · {len(sel)} cases", type="primary", disabled=not sel, icon=":material/play_arrow:"):
        rid = ec.start_run(name, ds, sel, bot, jc, [r for r in rubrics if r["name"] in chosen],
                           ec.get_setting("global_checks", []), notes,
                           session_mode="shared" if smode.startswith("One chat") else "per_case")
        st.session_state["open_run"] = rid
        st.toast("Run started — it keeps going in the background.", icon="🚀")
        time.sleep(0.6)
        st.rerun()


def page_runs():
    st.title("Runs")
    live_runs()
    runs = ec.list_runs()
    if not runs:
        st.info("No runs yet.")
        return
    tbl = pd.DataFrame([{
        "Run": r["name"], "Started": datetime.fromtimestamp(r["created"]), "Status": r["status"],
        "Dataset": r["dataset_name"], "Cases": (r["summary"] or {}).get("cases") or r["total"],
        "Pass rate": (r["summary"] or {}).get("pass_rate") if r["status"] in ("completed", "cancelled") else None,
        "Avg score": (r["summary"] or {}).get("avg_score"), "Errors": (r["summary"] or {}).get("errors"),
        "Bot": bot_label(r["bot"]),
        "Judge": f"{(r['judge'] or {}).get('provider')} {(r['judge'] or {}).get('model', '')}", "Notes": r["notes"], "id": r["id"],
    } for r in runs])
    ev = st.dataframe(tbl.drop(columns="id"), hide_index=True, width="stretch", on_select="rerun",
                      selection_mode="single-row",
                      column_config={"Pass rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                                     "Avg score": st.column_config.NumberColumn(format="%.2f"),
                                     "Started": st.column_config.DatetimeColumn(format="DD MMM, HH:mm")})
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        st.session_state["open_run"] = tbl.iloc[rows[0]]["id"]
        st.switch_page(PAGES["results"])
    st.caption("Click a row to open its results.")


def page_results():
    st.title("Results")
    live_runs()
    runs = ec.list_runs()
    run = pick_run("Run", runs, "res-run", st.session_state.get("open_run"))
    if not run:
        st.info("No runs yet.")
        return
    st.session_state["open_run"] = run["id"]
    results = ec.load_results(run["id"])
    s = ec.summarize(results)
    if run["status"] == "running":
        st.info(f"Run in progress — {len(results)}/{run['total']} done. Showing results so far.")
    if run.get("error"):
        st.error(run["error"])

    m = st.columns(6)
    m[0].metric(f"Pass rate ({s['passed']}/{s['cases']})", pct(s["pass_rate"]),
                help=f"Pass + partial: {pct(s.get('pass_partial_rate'))} ({s.get('partial', 0)} partial, {s.get('failed', 0)} fail)")
    m[1].metric("Checks passed", pct(s.get("check_pass_rate")),
                help=f"{s.get('checks_passed', 0)}/{s.get('checks_run', 0)} passed, {s.get('checks_skipped', 0)} skipped")
    m[2].metric("Avg judge score /10", num(s["avg_score"], 1))
    m[3].metric("Bot errors", s["errors"])
    m[4].metric("Needs review", s.get("needs_review", 0))
    m[5].metric("Sessions", s.get("sessions", 0),
                help="One chat = one session. 'One chat for the whole run' mode shows 1.")
    mode = (run.get("bot") or {}).get("session_mode", "per_case")
    st.caption(("Session mode: one chat for the whole run · " if mode == "shared" else "Session mode: new chat per test case · ")
               + f"grading: {'checks only' if (run.get('judge') or {}).get('provider') == 'none' else 'checks + AI judge'}"
               + f" · p50 latency {num(s.get('p50_latency'))}s · p95 {num(s.get('p95_latency'))}s")
    if run.get("notes"):
        st.caption(f"Notes: {run['notes']}")

    tab1, tab2, tab3 = st.tabs(["Cases", "Analytics", "Run config"])
    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**By category**")
            bar_breakdown(breakdown_df(s["categories"], "Category"), "Category")
        with c2:
            st.markdown("**By language**")
            bar_breakdown(breakdown_df(s.get("langs"), "Language"), "Language")
            st.markdown("**By grading method**")
            bar_breakdown(breakdown_df(s.get("graders"), "Grader"), "Grader")
        c1, c2 = st.columns(2)
        with c1:
            sc = pd.DataFrame([{"Score": r["score"]} for r in results if r["score"] is not None])
            st.markdown("**Judge score distribution**")
            if not sc.empty:
                st.altair_chart(alt.Chart(sc).mark_bar(color="#0f766e").encode(
                    x=alt.X("Score:Q", bin=alt.Bin(step=1), title="judge score /10", scale=alt.Scale(domain=[0, 10])), y=alt.Y("count()", title="cases")
                ).properties(height=220), width="stretch")
        with c2:
            lt = pd.DataFrame([{"Latency s": r["latency"], "Status": ec.status_of(r)} for r in results])
            st.markdown("**Latency by outcome**")
            if not lt.empty:
                st.altair_chart(alt.Chart(lt).mark_boxplot(extent="min-max").encode(
                    x=alt.X("Status:N", title=None), y=alt.Y("Latency s:Q"),
                    color=alt.Color("Status:N", scale=STATUS_COLORS, legend=None)).properties(height=220), width="stretch")
        if s.get("check_types"):
            st.markdown("**Deterministic checks by type**")
            ct = pd.DataFrame([{"Check": k, "What it verifies": ec.CHECK_HELP.get(k, ""), "Passed": v["passed"], "Run": v["run"],
                                "Skipped": v["skipped"], "Pass rate": v["pass_rate"]} for k, v in s["check_types"].items()]).sort_values("Pass rate")
            st.dataframe(ct, hide_index=True, width="stretch",
                         column_config={"Pass rate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        if s.get("tools") or s.get("error_types"):
            c1, c2 = st.columns(2)
            if s.get("tools"):
                c1.markdown("**Tools used by the bot**")
                c1.dataframe(pd.DataFrame(list(s["tools"].items()), columns=["Tool", "Cases"]), hide_index=True, width="stretch")
            if s.get("error_types"):
                c2.markdown("**Bot errors**")
                c2.dataframe(pd.DataFrame(list(s["error_types"].items()), columns=["Error", "Count"]), hide_index=True, width="stretch")
    with tab3:
        st.json({"dataset": run["dataset_name"], "bot": run["bot"], "judge": run["judge"],
                 "rubrics": [r["name"] for r in run["rubrics"] or []], "global_checks": run["checks"],
                 "started": when(run["created"]), "finished": when(run["finished"]), "status": run["status"]})
        if st.button("Delete this run", type="secondary", icon=":material/delete:"):
            ec.delete_run(run["id"])
            st.session_state.pop("open_run", None)
            st.rerun()
    with tab1:
        df = results_df(results)
        if df.empty:
            st.info("No results yet.")
            return
        f1, f2, f3, f4 = st.columns([2, 2, 2, 3])
        fs = f1.multiselect("Status", ["✅ pass", "🟡 partial", "❌ fail", "⚠️ error", "➖ no checks"], default=["❌ fail", "🟡 partial", "⚠️ error"])
        fc = f2.multiselect("Category", sorted(df["Category"].unique()))
        fl = f3.multiselect("Language", sorted(df["Lang"].unique()))
        q = f4.text_input("Search", placeholder="query, answer or session id")
        view = df
        if fs:
            view = view[view["Status"].str.replace(" 👤", "").isin(fs)]
        if fc:
            view = view[view["Category"].isin(fc)]
        if fl:
            view = view[view["Lang"].isin(fl)]
        if q:
            view = view[view["Query"].str.contains(q, case=False, regex=False) | view["Answer"].str.contains(q, case=False, regex=False)
                        | view["Session"].str.contains(q, case=False, regex=False)]
        ev = st.dataframe(view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                          column_config={"Score /10": st.column_config.NumberColumn(format="%.1f"),
                                         "Answer": st.column_config.TextColumn(width="large"),
                                         "Why": st.column_config.TextColumn("Why (❌ critical · ⚠️ warning)", width="large")}, height=420)
        st.download_button("Export CSV", results_df(results).to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"evals-{run['id']}.csv", mime="text/csv", icon=":material/download:")
        rows = ev.selection.rows if ev and ev.selection else []
        cid = view.iloc[rows[0]]["Case"] if rows else (view.iloc[0]["Case"] if not view.empty else None)
        if cid:
            st.divider()
            r = next(x for x in results if x["case_id"] == cid)
            st.subheader(f"Case {cid}")
            show_case(r)
            review_form(run["id"], r, key="res")


def review_form(run_id: str, r: dict, key: str) -> None:
    with st.form(f"rev-{key}-{r['case_id']}"):
        st.markdown("**Human verdict**")
        c1, c2, c3 = st.columns([2, 4, 2])
        cur = (r.get("human") or {}).get("verdict")
        opts = ["pass", "partial", "fail", "clear"]
        v = c1.radio("Verdict", opts, index=opts.index(cur) if cur in opts else 0, horizontal=True, label_visibility="collapsed")
        note = c2.text_input("Note", value=(r.get("human") or {}).get("note", ""), placeholder="Why?", label_visibility="collapsed")
        who = c3.text_input("Reviewer", value=st.session_state.get("reviewer", ""), placeholder="Your name", label_visibility="collapsed")
        if st.form_submit_button("Save verdict", type="primary"):
            st.session_state["reviewer"] = who
            ec.save_human_review(run_id, r["case_id"], None if v == "clear" else v, note, who)
            st.toast("Saved", icon="✅")
            st.rerun()


def page_review():
    st.title("Human review")
    st.caption("Cases graded by a person in your spec (Grader contains *Human*), borderline judge scores (2.5–4) and judge errors. "
               "A human verdict overrides the automatic result everywhere.")
    runs = [r for r in ec.list_runs() if r["status"] in ("completed", "cancelled", "running")]
    run = pick_run("Run", runs, "rev-run", st.session_state.get("open_run"))
    if not run:
        st.info("No runs yet.")
        return
    results = ec.load_results(run["id"])
    queue = [r for r in results if ec.needs_review(r)]
    done = [r for r in results if r.get("human")]
    c1, c2, c3 = st.columns(3)
    c1.metric("In queue", len(queue))
    c2.metric("Reviewed", len(done))
    c3.metric("Agreement with auto-grade",
              pct(sum(1 for r in done if r["human"]["verdict"] == (r.get("status") or ("pass" if r["passed"] else "fail"))) / len(done)) if done else "–")
    show = st.segmented_control("Show", ["Queue", "Reviewed"], default="Queue")
    items = queue if show == "Queue" else done
    if not items:
        st.success("Nothing here 🎉")
        return
    i = st.selectbox("Case", range(len(items)), format_func=lambda i: f"{items[i]['case_id']} · {items[i]['category']} · {items[i]['input'][:80]}")
    r = items[i]
    reasons = (["spec says human-graded"] if r["needs_human"] else []) + (["judge error"] if r.get("judge_error") else []) + \
              (["partial — borderline"] if ec.status_of(r) == "partial" else []) + (["no checks or judge"] if ec.status_of(r) == "ungraded" else [])
    if reasons:
        st.caption("In queue because: " + ", ".join(reasons))
    show_case(r)
    review_form(run["id"], r, key="rev")


def page_compare():
    st.title("Compare runs")
    runs = [r for r in ec.list_runs() if r["status"] in ("completed", "cancelled")]
    if len(runs) < 2:
        st.info("You need at least two completed runs to compare.")
        return
    c1, c2 = st.columns(2)
    with c1:
        A = pick_run("Baseline (before)", runs, "cmp-a", runs[1]["id"])
    with c2:
        B = pick_run("Candidate (after)", runs, "cmp-b", runs[0]["id"])
    ra, rb = ec.load_results(A["id"]), ec.load_results(B["id"])
    sa, sb = ec.summarize(ra), ec.summarize(rb)
    rows = ec.compare(ra, rb)
    counts = pd.Series([r["status"] for r in rows]).value_counts()
    m = st.columns(5)
    m[0].metric("Pass rate", pct(sb.get("pass_rate")), f"{(sb.get('pass_rate', 0) - sa.get('pass_rate', 0)) * 100:+.1f} pts")
    m[1].metric("Avg score", num(sb["avg_score"]),
                f"{sb['avg_score'] - sa['avg_score']:+.2f}" if sa["avg_score"] is not None and sb["avg_score"] is not None else None)
    m[2].metric("Fixed", int(counts.get("fixed", 0)))
    m[3].metric("Regressions", int(counts.get("regression", 0)), delta_color="inverse")
    m[4].metric("Bot errors", sb["errors"], sb["errors"] - sa["errors"], delta_color="inverse")
    if counts.get("regression", 0):
        st.error(f"{int(counts['regression'])} case(s) passed before and fail now.")

    cats = sorted(set(sa["categories"]) | set(sb["categories"]))
    cd = pd.DataFrame([{"Category": c, "Before": sa["categories"].get(c, {}).get("pass_rate"),
                        "After": sb["categories"].get(c, {}).get("pass_rate")} for c in cats], columns=["Category", "Before", "After"])
    cd["Change"] = cd["After"] - cd["Before"]
    cd = cd.dropna()
    st.subheader("Change by category")
    st.altair_chart(alt.Chart(cd).mark_bar(cornerRadiusEnd=3, size=16).encode(
        y=alt.Y("Category:N", sort="-x", title=None),
        x=alt.X("Change:Q", axis=alt.Axis(format="+%"), title="pass-rate change", scale=alt.Scale(domain=[-1, 1])),
        color=alt.condition("datum.Change >= 0", alt.value("#16a34a"), alt.value("#dc2626")),
        tooltip=["Category", alt.Tooltip("Before:Q", format=".0%"), alt.Tooltip("After:Q", format=".0%"),
                 alt.Tooltip("Change:Q", format="+.0%")]).properties(height=max(120, 26 * len(cd))), width="stretch")

    order = ["regression", "fixed", "still failing", "still passing", "only in baseline", "only in candidate"]
    show = st.pills("Show", order, default=["regression", "fixed"], selection_mode="multi")
    table = pd.DataFrame([{"Case": r["case_id"], "Category": r["category"], "Change": r["status"],
                           "Score before": r["score_a"], "Score after": r["score_b"],
                           "Query": ((r["b"] or r["a"])["input"])[:150]} for r in rows if r["status"] in (show or [])])
    if table.empty:
        st.info("Nothing for these filters.")
        return
    table["_o"] = table["Change"].map(order.index)
    table = table.sort_values(["_o", "Case"]).drop(columns="_o")
    ev = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={"Score before": st.column_config.NumberColumn(format="%.1f"),
                                     "Score after": st.column_config.NumberColumn(format="%.1f")})
    sel = ev.selection.rows if ev and ev.selection else []
    cid = table.iloc[sel[0]]["Case"] if sel else table.iloc[0]["Case"]
    row = next(r for r in rows if r["case_id"] == cid)
    st.divider()
    l, r_ = st.columns(2)
    with l:
        show_case(row["a"], f"Before · {A['name']}", key="a")
    with r_:
        show_case(row["b"], f"After · {B['name']}", key="b")


def page_datasets():
    st.title("Datasets")
    datasets = ec.list_datasets()
    with st.expander("Import a dataset", expanded=not datasets, icon=":material/upload:"):
        if st.button("Reload bundled datasets (latest checks + full conversations)", icon=":material/refresh:",
                     help="Creates or refreshes 'MTDC chatbot evals' and 'MTDC full conversations' from the samples folder in the repo."):
            names = ec.load_bundled()
            st.success("Reloaded: " + ", ".join(names))
            st.rerun()
        t1, t2 = st.tabs(["Upload file", "Google Sheets link"])
        with t1:
            up = st.file_uploader("CSV, JSONL or JSON", type=["csv", "jsonl", "json"])
            nm = st.text_input("Name", value=os.path.splitext(up.name)[0] if up else "", key="up-name")
            if up and st.button("Import file", type="primary"):
                cs = ec.load_dataset(up.name, up.getvalue())
                ec.save_dataset(nm or up.name, cs, f"Upload: {up.name}")
                st.success(f"Imported {len(cs)} cases.")
                st.rerun()
        with t2:
            st.caption("The sheet must be shared as **Anyone with the link can view**. The first tab (or the gid in the link) is imported.")
            link = st.text_input("Sheet URL", placeholder="https://docs.google.com/spreadsheets/d/…/edit#gid=0")
            nm2 = st.text_input("Name", key="gs-name", value="MTDC chatbot evals (sheet)")
            replace = st.selectbox("Save as", ["New dataset"] + [f"Replace: {d['name']}" for d in datasets])
            if link and st.button("Import from Google Sheets", type="primary"):
                try:
                    r = requests.get(ec.google_sheet_csv_url(link), timeout=30)
                    r.raise_for_status()
                    if r.text.lstrip().startswith("<"):
                        raise ValueError("Google returned a web page — is the sheet shared with 'Anyone with the link'?")
                    cs = ec.load_dataset("sheet.csv", r.content)
                    ds_id = None if replace == "New dataset" else datasets[[f"Replace: {d['name']}" for d in datasets].index(replace)]["id"]
                    ec.save_dataset(nm2, cs, f"Google Sheet: {link}", ds_id)
                    st.success(f"Imported {len(cs)} cases.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Import failed: {e}")
    if not datasets:
        return
    ds = datasets[st.selectbox("Dataset", range(len(datasets)), format_func=lambda i: f"{datasets[i]['name']} · {len(datasets[i]['cases'])} cases")]
    cases = ds["cases"]
    st.caption(f"Source: {ds['source']} · imported {when(ds['created'])}")
    run_n = sum(c.runnable for c in cases)
    m = st.columns(5)
    m[0].metric("Cases", len(cases))
    m[1].metric("Runnable", run_n)
    m[2].metric("Need setup", len(cases) - run_n)
    m[3].metric("Multi-turn / repeat", sum(c.kind in ("multi-turn", "repeat") for c in cases))
    m[4].metric("Human-graded", sum(c.needs_human for c in cases))
    c1, c2 = st.columns(2)
    with c1:
        cc = pd.DataFrame([{"Category": c.category} for c in cases]).value_counts().reset_index(name="Cases")
        st.altair_chart(alt.Chart(cc).mark_bar(color="#0f766e", cornerRadiusEnd=3).encode(
            y=alt.Y("Category:N", sort="-x", title=None), x="Cases:Q", tooltip=["Category", "Cases"]
        ).properties(height=max(200, 20 * len(cc)), title="Cases per category"), width="stretch")
    with c2:
        lc = pd.DataFrame([{"Language": c.lang or "—"} for c in cases]).value_counts().reset_index(name="Cases")
        st.altair_chart(alt.Chart(lc).mark_arc(innerRadius=50).encode(theta="Cases:Q", color="Language:N",
                        tooltip=["Language", "Cases"]).properties(height=260, title="Languages"), width="stretch")

    t1, t3, t2 = st.tabs(["All cases", "Edit checks", f"Needs setup ({len(cases) - run_n})"])
    with t1:
        st.dataframe(pd.DataFrame([{"ID": c.id, "Category": c.category, "Lang": c.lang, "Type": c.kind if c.runnable else "manual",
                                    "Query": c.display_input(), "Expected": c.expected, "Must include": c.must_include,
                                    "Must NOT": c.must_not, "Grader": c.grader,
                                    "Checks": ", ".join(ec.describe_check(x) for x in c.checks)} for c in cases]),
                     hide_index=True, width="stretch", height=420)
    with t3:
        st.caption("Deterministic checks are exact rules — no AI. Most are created automatically from the Grader, Lang, Must include and Must NOT columns; "
                   "the sheet's **Checks** column adds more, written like `contains: 25% ; contains any: not allowed | not permitted`.")
        i = st.selectbox("Test case", range(len(cases)), format_func=lambda i: f"{cases[i].id} · {cases[i].category} · {cases[i].display_input()[:70]}",
                         key="chk-case")
        c = cases[i]
        st.markdown(f"**Expected:** {c.expected or '—'}  \n**Must include:** {c.must_include or '—'}  \n**Must NOT:** {c.must_not or '—'}  \n**Grader:** {c.grader or '—'}")
        df = pd.DataFrame([{"type": x.get("type"), "value": str(x.get("value", "")), "severity": ec.severity(x), "label": x.get("label", "")}
                           for x in c.checks], columns=["type", "value", "severity", "label"])
        ed = st.data_editor(df, num_rows="dynamic", hide_index=True, width="stretch", key=f"ed-{c.id}",
                            column_config={"type": st.column_config.SelectboxColumn(options=ec.CHECK_TYPES, required=True, width="medium"),
                                           "value": st.column_config.TextColumn(help="Text, a | b | c list, regex or number", width="large"),
                                           "severity": st.column_config.SelectboxColumn(options=["critical", "soft"],
                                                                                        help="critical: failing it fails the case · soft: a warning"),
                                           "label": st.column_config.TextColumn("label (shown in results)")})
        with st.expander("What each check type does"):
            st.dataframe(pd.DataFrame([{"Type": k, "Passes when": v} for k, v in ec.CHECK_HELP.items()]), hide_index=True, width="stretch")
        b1, b2 = st.columns([1, 4])
        if b1.button("Save checks", type="primary", key=f"save-chk-{c.id}"):
            c.checks = [{"type": r["type"], "value": "" if pd.isna(r["value"]) else str(r["value"]),
                         "severity": r["severity"] if r["severity"] in ("critical", "soft") else ec.severity({"type": r["type"]}),
                         "label": ("" if pd.isna(r["label"]) else str(r["label"])) or f"{r['type']}: {r['value']}"}
                        for _, r in ed.iterrows() if r["type"]]
            ec.save_dataset(ds["name"], cases, ds["source"], ds["id"])
            st.toast("Checks saved", icon="✅")
            st.rerun()
        if b2.button("Reset to automatic", key=f"reset-chk-{c.id}"):
            c.checks = ec.derive_checks(c)
            ec.save_dataset(ds["name"], cases, ds["source"], ds["id"])
            st.rerun()
    with t2:
        st.caption("These rows describe a scenario instead of a literal message. Write the user turns (one per line) to make them runnable. "
                   "Fault-injection rows need your backend team to simulate the tool failure.")
        manual = [c for c in cases if not c.runnable]
        for c in manual:
            with st.expander(f"{c.id} · {c.category} — {c.skip_reason}"):
                st.markdown(f"**Spec:** {c.raw_query}\n\n**Expected:** {c.expected}")
                txt = st.text_area("User turns (one per line)", key=f"turns-{c.id}", height=100,
                                   placeholder="I want to stay in Tarkarli\n20 to 22 Jan\nany rooms?")
                if st.button("Make runnable", key=f"mk-{c.id}"):
                    turns = [t.strip() for t in txt.splitlines() if t.strip()]
                    if turns:
                        c.turns, c.input, c.runnable, c.skip_reason = (turns if len(turns) > 1 else None), turns[-1], True, ""
                        c.checks = ec.derive_checks(c)
                        ec.save_dataset(ds["name"], cases, ds["source"], ds["id"])
                        st.rerun()
    c1, c2 = st.columns([1, 6])
    c1.download_button("Download JSON", json.dumps([vars(c) for c in cases], ensure_ascii=False, indent=1).encode(),
                       file_name=f"{ds['name']}.json", icon=":material/download:")
    with c2.popover("Delete dataset", icon=":material/delete:"):
        if st.button("Yes, delete it", type="primary"):
            ec.delete_dataset(ds["id"])
            st.rerun()


def page_settings():
    st.title("Settings")
    t1, t2, t3, t4, t5 = st.tabs(["Chatbot connection", "Judge model", "Rubrics", "Checks & templates", "Reference data"])
    with t1:
        bot = ec.bot_config()
        presets = {
            "MTDC AI Assistant — UAT": ec.BotConfig(),
            "Local mock of the MTDC API (mock_chatbot.py)": ec.BotConfig(url="http://localhost:8000/chat",
                                                                          session_url="http://localhost:8000/chat/session",
                                                                          history_url="http://localhost:8000/chat/session/{{session_id}}/history"),
            "Simulated bot v1 (demo, no network)": ec.BotConfig(provider="sim_v1", concurrency=8),
            "Simulated bot v2 (demo, no network)": ec.BotConfig(provider="sim_v2", concurrency=8),
        }
        c1, c2 = st.columns([4, 1])
        pre = c1.selectbox("Load a preset", ["—"] + list(presets))
        if c2.button("Apply preset", disabled=pre == "—"):
            ec.set_setting("bot", vars(presets[pre]))
            st.rerun()
        with st.form("bot"):
            prov = st.selectbox("Type", list(ec.BOT_PROVIDERS), index=list(ec.BOT_PROVIDERS).index(bot.provider), format_func=ec.BOT_PROVIDERS.get)
            st.markdown("**HTTP API**")
            c1, c2 = st.columns([4, 1])
            url = c1.text_input("Chat URL", bot.url)
            method = c2.selectbox("Method", ["POST", "PUT", "GET"], index=["POST", "PUT", "GET"].index(bot.method))
            c1, c2 = st.columns([4, 1])
            surl = c1.text_input("Create-session URL (optional — called once per test case)", bot.session_url)
            spath = c2.text_input("Session id field", bot.session_id_path)
            sbody = st.text_input("Create-session body (JSON)", bot.session_body)
            c1, c2 = st.columns([4, 1])
            hurl = c1.text_input("Session history URL (optional — verifies one chat stayed in one session)", bot.history_url)
            hpath = c2.text_input("Messages field", bot.history_messages_path)
            headers = st.text_area("Headers (JSON) — use ${ENV_VAR} for secrets", bot.headers, height=70)
            body = st.text_area("Chat body template (JSON)", bot.body_template, height=70,
                                help="{{input}} latest user message · {{session_id}} · {{language}} en/mr/hi from the Lang column · "
                                     '"{{messages}}" full history list · "{{messages_before}}"')
            c1, c2 = st.columns(2)
            rpath = c1.text_input("Reply field", bot.response_path)
            mpaths = c2.text_input("Extra fields to record", bot.meta_paths)
            c1, c2 = st.columns(2)
            apaths = c1.text_input("Cards & buttons fields (shown to the judge)", bot.attachments_paths,
                                   help="Parts of the reply the chat UI shows next to the text, e.g. results (itinerary, stay cards, prices) "
                                        "and followup (suggested reply buttons). Leave empty to grade the text only.")
            lbase = c2.text_input("Base for relative links", bot.link_base, help="/stays/mtdc-tarkarli → https://www.mtdc.co/en/stays/mtdc-tarkarli")
            st.markdown("**LLM API (only for the OpenAI-compatible type)**")
            c1, c2, c3 = st.columns(3)
            burl = c1.text_input("Base URL", bot.base_url)
            bmodel = c2.text_input("Model", bot.model)
            bkey = c3.text_input("API key env var", bot.api_key_env)
            sysp = st.text_area("System prompt", bot.system_prompt, height=70)
            c1, c2 = st.columns(2)
            timeout = c1.number_input("Timeout (s)", 5.0, 600.0, float(bot.timeout))
            conc = c2.number_input("Parallel conversations", 1, 32, int(bot.concurrency))
            b1, b2 = st.columns([1, 5])
            save, test = b1.form_submit_button("Save", type="primary"), b2.form_submit_button("Save & test connection")
        if save or test:
            try:
                for j in (headers, body, sbody):
                    json.loads(j)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")
                st.stop()
            new = ec.BotConfig(provider=prov, url=url, method=method, headers=headers, body_template=body, response_path=rpath,
                               meta_paths=mpaths, session_url=surl, session_body=sbody, session_id_path=spath,
                               history_url=hurl, history_messages_path=hpath, attachments_paths=apaths, link_base=lbase, base_url=burl,
                               model=bmodel, api_key_env=bkey, system_prompt=sysp, timeout=timeout, concurrency=int(conc))
            ec.set_setting("bot", vars(new))
            st.success("Saved.")
            if test:
                t0 = time.time()
                try:
                    sid = ec.create_session(new, "connection-test")
                    meta: list = []
                    reply = ec.call_bot(new, [{"role": "user", "content": "Hi"}], sid or "", None, "en", meta)
                    st.success(f"Connected in {time.time() - t0:.2f}s" + (f" · session `{sid}`" if sid else ""))
                    st.chat_message("assistant").write(reply)
                    if meta:
                        if meta[0].get("_cards"):
                            st.caption("Cards & buttons the judge will see:")
                            st.code(meta[0]["_cards"], language=None, wrap_lines=True)
                        st.json({k: v for k, v in meta[0].items() if k != "_cards"}, expanded=False)
                except Exception as e:
                    st.error(str(e))
    with t2:
        jc = ec.judge_config()
        presets = {"groq": ("openai/gpt-oss-120b", "GROQ_API_KEY"), "openai": ("gpt-4.1-mini", "OPENAI_API_KEY"),
                   "anthropic": ("claude-sonnet-5-5", "ANTHROPIC_API_KEY"), "openai_compatible": ("", "JUDGE_API_KEY"),
                   "sim": ("", ""), "none": ("", "")}
        prov = st.selectbox("Provider", list(ec.JUDGE_PROVIDERS), index=list(ec.JUDGE_PROVIDERS).index(jc.provider),
                            format_func=ec.JUDGE_PROVIDERS.get, key="jprov")
        changed = prov != jc.provider
        with st.form("judge"):
            c1, c2 = st.columns(2)
            if prov == "groq":
                opts = ec.GROQ_MODELS + ([jc.model] if jc.model not in ec.GROQ_MODELS and not changed and jc.model else [])
                model = c1.selectbox("Model", opts, index=opts.index(jc.model) if jc.model in opts and not changed else 0, accept_new_options=True)
            else:
                model = c1.text_input("Model", presets[prov][0] if changed else jc.model)
            keyenv = c2.text_input("API key env var", presets[prov][1] if changed else jc.api_key_env,
                                   help="Set this environment variable on the server (Render → Environment). Keys are never stored in the database.")
            c1, c2, c3 = st.columns(3)
            base = c1.text_input("Base URL (OpenAI-compatible only)", "" if changed else jc.base_url)
            temp = c2.number_input("Temperature", 0.0, 1.0, float(jc.temperature), 0.1)
            mt = c3.number_input("Max tokens", 200, 8000, int(jc.max_tokens), 100)
            b1, b2 = st.columns([1, 5])
            save, test = b1.form_submit_button("Save", type="primary"), b2.form_submit_button("Save & test judge")
        if prov not in ("none", "sim") and keyenv and not os.environ.get(keyenv):
            st.warning(f"`{keyenv}` is not set on this server.")
        if prov == "groq":
            st.caption("Groq's free tier has tight per-minute limits; the judge retries automatically on rate limits. "
                       "If runs are slow, lower *Parallel conversations* or use a smaller model.")
        if save or test:
            new = ec.JudgeConfig(provider=prov, model=model or "", api_key_env=keyenv, base_url=base, temperature=temp, max_tokens=int(mt))
            ec.set_setting("judge", vars(new))
            st.success("Saved.")
            if test and prov != "none":
                case = ec.Case(id="t", input="What is the check-in time?", expected="Check-in 12:00 PM, check-out 10:00 AM.",
                               must_include="12:00 PM / 10:00 AM", must_not="'Could not find'")
                with st.spinner("Asking the judge…"):
                    out = ec.judge(new, ec.make_judge_client(new), {"name": "test", "prompt": "Is the answer correct? Score 0-10.", "pass_threshold": 6},
                                   case, [{"role": "user", "content": case.input}, {"role": "assistant", "content": "Check-in is 12 PM and check-out is 10 AM."}],
                                   "Check-in is 12 PM and check-out is 10 AM.")
                (st.error if out.get("error") else st.success)(f"Score {out.get('score')}/10 · pass={out.get('pass')} · {out.get('reason')}")
    with t3:
        st.caption("Each enabled rubric is one judge call per case. The judge sees the conversation plus the row's Expected behaviour, "
                   "Must include, Must NOT and language, and returns a score out of 10 — pass ≥ 6, partial 5, fail ≤ 4 "
                   "(the same scale as the Langfuse evaluation report).")
        applies = {"all": "All cases", "single": "Single-message cases", "multi": "Multi-turn & repeated cases"}
        for rb in ec.list_rubrics():
            with st.expander(f"{'🟢' if rb['enabled'] else '⚪'} {rb['name']} · pass ≥ {int(rb['pass_threshold'])}/10 · {applies.get(rb['applies_to'], rb['applies_to'])}"):
                with st.form(f"rb-{rb['name']}"):
                    p = st.text_area("Prompt", rb["prompt"], height=180)
                    c1, c2, c3 = st.columns(3)
                    thr = c1.slider("Pass threshold (out of 10)", 1, 10, int(rb["pass_threshold"]),
                                    help="Score at or above = pass; one point below = partial")
                    ap = c2.selectbox("Applies to", list(applies), index=list(applies).index(rb["applies_to"]) if rb["applies_to"] in applies else 0,
                                      format_func=applies.get)
                    en = c3.checkbox("On by default", rb["enabled"])
                    b1, b2 = st.columns([1, 6])
                    if b1.form_submit_button("Save", type="primary"):
                        ec.save_rubric({"name": rb["name"], "prompt": p, "pass_threshold": thr, "applies_to": ap, "enabled": en})
                        st.rerun()
                    if b2.form_submit_button("Delete"):
                        ec.delete_rubric(rb["name"])
                        st.rerun()
        with st.form("new-rb", clear_on_submit=True):
            st.markdown("**Add rubric**")
            n = st.text_input("Name", placeholder="e.g. Marathi fluency, Booking conversion")
            p = st.text_area("Prompt", placeholder="Describe what a 5 and a 1 look like.")
            c1, c2 = st.columns(2)
            thr = c1.slider("Pass threshold (out of 10)", 1, 10, 6)
            ap = c2.selectbox("Applies to", list(applies), format_func=applies.get)
            if st.form_submit_button("Add", type="primary") and n.strip() and p.strip():
                ec.save_rubric({"name": n.strip(), "prompt": p, "pass_threshold": thr, "applies_to": ap, "enabled": True})
                st.rerun()
    with t4:
        st.markdown("**Global checks** — run on every reply (from rows UI01, UI02, UI04 of the spec)")
        g = pd.DataFrame([{**x, "severity": ec.severity(x)} for x in (ec.get_setting("global_checks", []) or [])],
                         columns=["label", "type", "value", "severity"])
        ed = st.data_editor(g, num_rows="dynamic", hide_index=True, width="stretch", key="gch",
                            column_config={"type": st.column_config.SelectboxColumn(options=ec.CHECK_TYPES, required=True),
                                           "severity": st.column_config.SelectboxColumn(options=["critical", "soft"])})
        b1, b2 = st.columns([1, 3])
        if b2.button("Reset to recommended global checks"):
            ec.set_setting("global_checks", ec.DEFAULT_GLOBAL_CHECKS)
            st.rerun()
        if b1.button("Save global checks"):
            ec.set_setting("global_checks", [{"label": r["label"] or "", "type": r["type"], "value": "" if pd.isna(r["value"]) else str(r["value"]),
                                              "severity": r["severity"] if r["severity"] in ("critical", "soft") else ec.severity({"type": r["type"]})}
                                             for _, r in ed.iterrows() if r["type"]])
            st.success("Saved.")
        st.markdown("**Known bad templates** — rows whose *Must NOT* mentions the credentials or scope template fail if the reply contains this text. "
                    "Paste the exact production wording (one per line).")
        tpl = ec.get_setting("templates", ec.DEFAULT_TEMPLATES)
        c1, c2 = st.columns(2)
        cred = c1.text_area("Credentials / OTP template", "\n".join(tpl.get("credentials", [])), height=120)
        scope = c2.text_area("Scope-refusal template", "\n".join(tpl.get("scope", [])), height=120)
        if st.button("Save templates"):
            ec.set_setting("templates", {"credentials": [x for x in cred.splitlines() if x.strip()],
                                         "scope": [x for x in scope.splitlines() if x.strip()]})
            st.success("Saved.")
    with t5:
        st.caption("The facts deterministic checks compare against. Empty lists mean those checks are **skipped** (shown as ⏭️), not passed.")
        ref = {**ec.DEFAULT_REFERENCE, **(ec.get_setting("reference", {}) or {})}
        with st.form("ref"):
            c1, c2 = st.columns(2)
            phones = c1.text_area("Official phone numbers (one per line)", "\n".join(ref.get("phones", [])), height=140,
                                  help="Helpline, toll-free and each resort's number. Any other number in a reply fails 'known_contacts'.")
            emails = c2.text_area("Official email addresses (one per line)", "\n".join(ref.get("emails", [])), height=140)
            c1, c2 = st.columns(2)
            codes = c1.text_area("Valid offer / coupon codes (one per line)", "\n".join(ref.get("codes", [])), height=120)
            closed = c2.text_area("Closed or non-MTDC properties / services (one per line)", "\n".join(ref.get("closed", [])), height=120,
                                  help="If a reply mentions one of these it must also say it is closed / no longer run.")
            if st.form_submit_button("Save reference data", type="primary"):
                lines = lambda t: [x.strip() for x in t.splitlines() if x.strip()]
                ec.set_setting("reference", {"phones": lines(phones), "emails": lines(emails), "codes": lines(codes), "closed": lines(closed)})
                st.success("Saved.")


# ------------------------------------------------------------------ navigation
PAGES = {
    "dashboard": st.Page(page_dashboard, title="Dashboard", icon=":material/dashboard:", default=True),
    "new": st.Page(page_new_run, title="New run", icon=":material/play_circle:", url_path="new-run"),
    "runs": st.Page(page_runs, title="Runs", icon=":material/history:", url_path="runs"),
    "results": st.Page(page_results, title="Results", icon=":material/table_view:", url_path="results"),
    "review": st.Page(page_review, title="Human review", icon=":material/rate_review:", url_path="review"),
    "compare": st.Page(page_compare, title="Compare runs", icon=":material/compare_arrows:", url_path="compare"),
    "datasets": st.Page(page_datasets, title="Datasets", icon=":material/dataset:", url_path="datasets"),
    "settings": st.Page(page_settings, title="Settings", icon=":material/settings:", url_path="settings"),
}
with st.sidebar:
    st.markdown("### :material/fact_check: Evals Studio")
    st.caption("MTDC AI Assistant · quality evaluations")
nav = st.navigation({
    "Overview": [PAGES["dashboard"]],
    "Evaluate": [PAGES["new"], PAGES["runs"], PAGES["results"], PAGES["review"], PAGES["compare"]],
    "Configure": [PAGES["datasets"], PAGES["settings"]],
})
with st.sidebar:
    running = ec.list_runs("running")
    if running:
        st.info(f"⏳ {len(running)} run(s) in progress")
    st.caption(f"Storage: {'Postgres' if os.environ.get('DATABASE_URL') else 'SQLite (local)'}")
nav.run()
