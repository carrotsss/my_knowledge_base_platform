#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG问答评估 - 单文件一步到位：xlsx -> 收集 -> 双裁判 -> 指标 + 错题环节诊断
（独立脚本，只依赖 requests / openai / openpyxl 三个第三方包）

用法（服务器上）：
    python run_all.py 新问答数据集100.xlsx             # 全流程（约30-60分钟）
    python run_all.py 新问答数据集100.xlsx --limit 3    # 先冒烟3题验证连通和召回命中
    python run_all.py 新问答数据集100.xlsx --resume eval_runs/20260903_1010
                                                      # 中断后续跑（复用该批次已收/已判数据）

xlsx列要求：生成问题/生成答案/原文依据/来源目录 必填，序号/PDF页面来源 可选。

产物全在 eval_runs/{时间戳}/ 一个目录：
    summary.json            汇总指标（含批次时间、接口地址、请求参数）
    detail.csv              每题明细
    eval_report.xlsx        人读报告（评估汇总 / 未答对清单 / 每题明细，未答对整行标色）
    diagnose.xlsx           错题环节诊断（检索/排序/生成/裁判分歧 + 每题完整档案）
    eval_raw/ judge_raw/    每题原始返回（断点续跑用）
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter

import requests
from openpyxl import load_workbook

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ========================== 配置区 ==========================
RAG_URL = "http://172.28.106.163:8000/api/flow-agent/chat/debug"

LLM_JUDGES = {
    "deepseek": {"model": "DeepSeek-V4-Flash", "base_url": "http://10.20.2.11:8004/v1/",
                 "extra_body": {"chat_template_kwargs": {"thinking": False}}},
    "qwen": {"model": "Qwen3.6-27B-FP8", "base_url": "http://10.20.2.11:8006/v1/",
             # qwen系列关思考是 enable_thinking，不是 thinking
             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
}

BASE_PAYLOAD = {
    "session_id": "__default__",
    "top_k": 80,
    "sources": ["vector", "es", "graph_rag"],
    # "collection_name": "",
    # "es_mode": "fine",
    # "es_father_index": "",
    # "es_fine_index": "",
    # "graph_workspace": "",
    # "enable_sub_queries": False,
}

TOPK_LIST = [1, 3, 5, 10, 20]
RAG_TIMEOUT = 180
RAG_RETRY = 2
LLM_TIMEOUT = 120
LLM_RETRY = 3
SLEEP_SEC = 1.2
RUNS_ROOT = "eval_runs"
# ============================================================

GRADE_CN = {"correct": "完全正确", "partial": "部分正确", "incorrect": "完全不正确",
            "judge_fail": "裁判失败"}
GRADE_ORDER = {"correct": 0, "partial": 1, "incorrect": 2}


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "-"


# --------------------- xlsx题目库 ---------------------
def parse_xlsx(path: str) -> list:
    wb = load_workbook(path, read_only=True)
    ws = wb.worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    idx = {h: i for i, h in enumerate(header)}
    for need in ("生成问题", "生成答案", "原文依据", "来源目录"):
        if need not in idx:
            sys.exit(f"xlsx缺少列: {need}，实际列: {header}")
    pages_i = idx.get("PDF页面来源")

    items, problems = [], []
    for r in rows[1:]:
        if r is None or all(c is None for c in r):
            continue
        q = str(r[idx["生成问题"]] or "").strip()
        if not q:
            continue
        m = re.search(r"\d+", str(r[idx["序号"]] or "")) if "序号" in idx else None
        qid = int(m.group()) if m else len(items) + 1
        items.append({
            "qid": qid,
            "question": q,
            "answer": str(r[idx["生成答案"]] or "").strip(),
            "evidence": str(r[idx["原文依据"]] or "").strip(),
            "pages": str(r[pages_i] or "").strip() if pages_i is not None else "",
            "source_dir": str(r[idx["来源目录"]] or "").strip(),
        })
        if not items[-1]["answer"]:
            problems.append(f"qid={qid} 生成答案为空")
        if not items[-1]["source_dir"]:
            problems.append(f"qid={qid} 来源目录为空（召回指标无法计算）")
    items.sort(key=lambda x: x["qid"])
    qids = [i["qid"] for i in items]
    if len(qids) != len(set(qids)):
        problems.append(f"存在重复qid: {[q for q in qids if qids.count(q) > 1]}")
    print(f"题目库: {path} -> {len(items)} 题（qid {qids[0]}-{qids[-1]}）")
    for p in problems:
        print(" 警告:", p)
    return items


# --------------------- 文档名归一化与匹配 ---------------------
_STRIP_SEP = re.compile(r"^[\d]+([/.\-_\s]+|$)")
_CLEAN_SEP = re.compile(r"[\s/\-_.·、，,;；:：()（）\[\]【】「」''\"\"']")


def norm_doc_name(name: str) -> str:
    """'53750_02 内外部风险...【脱敏版】.pptx' 与 '100/02 内外部风险...【脱敏版】'
    归一到同一串：全角转半角、去扩展名、迭代剥数字前缀、删分隔符标点"""
    s = unicodedata.normalize("NFKC", str(name)).lower().strip()
    s = re.sub(r"\.(pdf|docx?|xlsx?|pptx?|txt)$", "", s)
    while True:
        new = _STRIP_SEP.sub("", s)
        if new == s:
            break
        s = new
    return _CLEAN_SEP.sub("", s)


def doc_match(gt_dir: str, source_file: str) -> bool:
    a, b = norm_doc_name(gt_dir), norm_doc_name(source_file)
    return bool(a) and bool(b) and (a in b or b in a)


# --------------------------- 收集 ---------------------------
def collect_path(qid: int, raw_dir: str) -> str:
    return os.path.join(raw_dir, f"{qid:04d}.json")


def is_collected(qid: int, raw_dir: str) -> bool:
    try:
        with open(collect_path(qid, raw_dir), encoding="utf-8") as f:
            return json.load(f).get("success", False)
    except Exception:
        return False


def collect_one(session, qid: int, question: str, raw_dir: str) -> dict:
    payload = dict(BASE_PAYLOAD, query=question)
    record = {
        "qid": qid,
        "question": question,
        "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    start = time.time()
    last_err = ""
    for attempt in range(RAG_RETRY + 1):
        try:
            resp = session.post(RAG_URL, headers={"accept": "application/json"},
                                json=payload, timeout=RAG_TIMEOUT)
            record["cost_ms"] = int((time.time() - start) * 1000)
            resp.raise_for_status()
            record["success"] = True
            record["response"] = resp.json()
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < RAG_RETRY:
                time.sleep(3)
    else:
        record["cost_ms"] = int((time.time() - start) * 1000)
        record["success"] = False
        record["error"] = last_err
    with open(collect_path(qid, raw_dir), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=1)
    return record


# --------------------- 从原始返回提取字段 ---------------------
def extract_answer(response: dict) -> str:
    data = response.get("data", response) or {}
    ans = data.get("answer") or data.get("answer_clean") or ""
    return re.sub(r"<sup>.*?</sup>", "", str(ans)).strip()


def extract_chunks(response: dict) -> list:
    data = response.get("data", response) or {}
    retrieval = data.get("retrieval", {}) or {}
    chunks = retrieval.get("chunks") or data.get("all_sources") or []
    return sorted(chunks, key=lambda c: c.get("index", 0))


# --------------------------- 裁判 ---------------------------
JUDGE_PROMPT = """你是RAG系统评估助手，对照参考答案判断系统回答的质量等级。

【问题】{question}
【参考答案】{answer}
【参考依据（原文摘录）】{evidence}
【系统回答】{rag_answer}

评分标准（三选一）：
- correct（完全正确）：核心事实、数值与参考答案一致，无关键错误、无编造
- partial（部分正确）：方向正确但不完整，或存在次要错误（如多问只答对一部分、数值有偏差但主体正确）
- incorrect（完全不正确）：关键信息错误、答非所问、编造内容，或称无相关信息而参考答案明确存在

只输出一行JSON，格式：{{"grade": "correct|partial|incorrect", "reason": "一句话理由"}}"""


def judge_path(qid: int, judge: str, judge_dir: str) -> str:
    return os.path.join(judge_dir, f"{qid:04d}_{judge}.json")


def load_judged(qid: int, judge: str, judge_dir: str):
    try:
        with open(judge_path(qid, judge, judge_dir), encoding="utf-8") as f:
            d = json.load(f)
        return d if d.get("success") else None
    except Exception:
        return None


def parse_grade(text: str) -> dict:
    """从裁判返回中提取JSON评分，容忍前后有多余文字"""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if d.get("grade") in ("correct", "partial", "incorrect"):
                return {"grade": d["grade"], "reason": str(d.get("reason", ""))[:200]}
        except json.JSONDecodeError:
            pass
    raise ValueError(f"无法解析裁判输出: {text[:200]}")


def judge_one(client, judge_cfg: dict, item: dict, rag_answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=item["question"], answer=item["answer"],
        evidence=item.get("evidence", ""), rag_answer=rag_answer)
    last_err = ""
    for attempt in range(LLM_RETRY):
        try:
            resp = client.chat.completions.create(
                model=judge_cfg["model"],
                messages=[{"role": "user", "content": prompt}],
                timeout=LLM_TIMEOUT,
                extra_body=judge_cfg.get("extra_body") or None,
            )
            return {"success": True, **parse_grade(resp.choices[0].message.content or "")}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2)
    return {"success": False, "error": last_err}


# --------------------------- 召回指标 ---------------------------
def retrieval_metrics(item: dict, chunks: list) -> dict:
    """返回 first_hit_rank（1-based，未命中为None）及派生指标"""
    gt_dirs = [d.strip() for d in re.split(r"[;；]", item["source_dir"]) if d.strip()]
    first_hit_rank = None
    for c in chunks:
        if any(doc_match(g, c.get("source_file", "")) for g in gt_dirs):
            first_hit_rank = c.get("index", 0)
            if not isinstance(first_hit_rank, int) or first_hit_rank < 1:
                first_hit_rank = chunks.index(c) + 1
            break
    hits = {f"hit@{k}": int(first_hit_rank is not None and first_hit_rank <= k)
            for k in TOPK_LIST}
    return {
        "first_hit_rank": first_hit_rank,
        "mrr": (1.0 / first_hit_rank) if first_hit_rank else 0.0,
        **hits,
    }


# --------------------- 错题环节判定 ---------------------
def judge_name(j: str) -> str:
    return "DS" if j == "deepseek" else j


def worst_of(r: dict, judge_keys: list):
    gs = [r.get(f"grade_{j}") for j in judge_keys]
    gs = [g for g in gs if g in GRADE_ORDER]
    return max(gs, key=lambda g: GRADE_ORDER[g]) if gs else None


def classify(r: dict, judge_keys: list) -> str:
    if r.get("status") != "ok":
        return "收集失败（接口调用出错，无法诊断）"
    rank = r.get("first_hit_rank")
    rank_txt = "召回未命中（目标文档不在top20）" if rank is None else f"召回第{rank}名"
    real = [r.get(f"grade_{j}") for j in judge_keys if r.get(f"grade_{j}") in GRADE_ORDER]
    if not real:
        return f"裁判缺失（答案未判定）｜{rank_txt}"
    worst = max(real, key=GRADE_ORDER.get)
    if worst in ("partial", "incorrect"):
        if rank is None:
            label = "检索环节：目标文档未进top20"
        elif rank == 1:
            label = "生成环节：目标文档排第1，材料充足仍答错"
        elif rank <= 5:
            label = f"生成环节：目标文档排第{rank}，材料在前列仍答错"
        else:
            label = f"检索排序：目标文档仅排第{rank}，生成时可能未被有效利用"
    else:
        if rank is None:
            label = "召回口径问题：答案判对但目标文档未进top20（信息来自其他文档）"
        else:
            label = "全对"
    if len(set(real)) > 1:
        label += "｜裁判分歧"
    return label


def build_row(item: dict, rec: dict, judge_results: dict, judge_keys: list) -> dict:
    r = {"qid": item["qid"], "question": item["question"], "status": "ok",
         "tested_at": rec.get("collected_at", ""), "answer": item["answer"],
         "evidence": item.get("evidence", ""), "pages": item.get("pages", ""),
         "source_dir": item["source_dir"], "chunks": [], "citations": []}
    if not rec.get("success"):
        r["status"] = "collect_fail"
        r["error"] = rec.get("error", "")
    else:
        resp = rec.get("response", {})
        r["rag_answer"] = extract_answer(resp)
        r["chunks"] = extract_chunks(resp)
        r["citations"] = [c.get("source_file", "") for c in resp.get("data", {}).get("citations", [])
                          if isinstance(c, dict)]
        m = retrieval_metrics(item, r["chunks"])
        r.update(m)
    for j in judge_keys:
        res = judge_results.get(j) or {}
        if res.get("success"):
            r[f"grade_{j}"] = res["grade"]
            r[f"reason_{j}"] = res.get("reason", "")
        else:
            r[f"grade_{j}"] = "judge_fail"
            r[f"reason_{j}"] = res.get("error", "未判定")
    r["label"] = classify(r, judge_keys)
    return r


def load_run_rows(run_dir, gt_map, qids, judge_keys, with_fail):
    """从批次目录读取原始数据组装诊断行；默认只挑错误题（判分未全对或召回未命中）"""
    raw_dir = os.path.join(run_dir, "eval_raw")
    judge_dir = os.path.join(run_dir, "judge_raw")
    rows = []
    for qid, item in sorted(gt_map.items()):
        if qids and qid not in qids:
            continue
        try:
            with open(os.path.join(raw_dir, f"{qid:04d}.json"), encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            rec = {"success": False, "error": "文件不存在"}
        judge_results = {}
        for j in judge_keys:
            try:
                with open(os.path.join(judge_dir, f"{qid:04d}_{j}.json"), encoding="utf-8") as f:
                    judge_results[j] = json.load(f)
            except Exception:
                judge_results[j] = None
        r = build_row(item, rec, judge_results, judge_keys)
        if r.get("chunks"):
            r["top1_source_file"] = r["chunks"][0].get("source_file", "") if r["chunks"] else ""
        worst = worst_of(r, judge_keys)
        is_error = worst in ("partial", "incorrect") or r.get("first_hit_rank") is None
        if qids or with_fail or (r["status"] == "ok" and is_error):
            rows.append(r)
    sev = {"incorrect": 0, "partial": 1, None: 2, "correct": 3}
    rows.sort(key=lambda r: (sev.get(worst_of(r, judge_keys), 2),
                             r.get("first_hit_rank") or 99, r["qid"]))
    return rows


# --------------------- xlsx报告 ---------------------
# XML 1.0 合法字符：\t \n \r、0x20-0xD7FF、0xE000-0xFFFD、0x10000-0x10FFFF
# 控制符之外，孤立代理对(\uD800-\uDFFF)、￾￿ 同样会让 lxml/openpyxl 崩溃
_XML_OK = ((0x09, 0x0A), (0x0D, 0x0D), (0x20, 0xD7FF),
           (0xE000, 0xFFFD), (0x10000, 0x10FFFF))


def _t(v):
    """转str并只保留XML兼容字符（控制符、孤立代理对等全部剔除）"""
    if v is None:
        return ""
    return "".join(ch for ch in str(v) if any(lo <= ord(ch) <= hi for lo, hi in _XML_OK))


def write_xlsx(summary: dict, rows: list, judge_keys: list, path: str):
    """评估报告：评估汇总 / 未答对清单 / 每题明细"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    grade_fill = {"完全正确": PatternFill("solid", fgColor="C6EFCE"),
                  "部分正确": PatternFill("solid", fgColor="FFEB9C"),
                  "完全不正确": PatternFill("solid", fgColor="FFC7CE"),
                  "裁判失败": PatternFill("solid", fgColor="D9D9D9")}
    row_fill = {"incorrect": PatternFill("solid", fgColor="FFE4E1"),
                "partial": PatternFill("solid", fgColor="FFF6DA")}
    head_font = Font(bold=True)
    title_font = Font(bold=True, size=13)
    wrap = Alignment(wrap_text=True, vertical="top")

    def worst_grade(r: dict):
        gs = [r.get(f"grade_{j}") for j in judge_keys]
        gs = [g for g in gs if g in GRADE_ORDER]
        return max(gs, key=lambda g: GRADE_ORDER[g]) if gs else None

    wb = Workbook()

    # ---- sheet1 评估汇总 ----
    ws = wb.active
    ws.title = "评估汇总"
    n_ok, n_total = summary["n_valid"], summary["n_questions"]
    n_bad = sum(1 for r in rows if worst_grade(r) in ("partial", "incorrect"))
    lines = [("RAG评估汇总", None),
             ("测试批次", summary.get("run_id", "")),
             ("开始时间", summary.get("started_at", "")),
             ("报告生成时间", summary["generated_at"]),
             ("RAG接口", summary.get("rag_url", "")),
             ("题目数", n_total),
             ("有效题数", f'{n_ok}（收集失败 {summary["n_collect_fail"]}）'),
             ("未答对需关注（任一裁判未判完全正确）", n_bad),
             ("top20未命中来源目录", summary["n_doc_unmatched"]),
             ("", None),
             ("—— 召回指标 ——", None),
             ("MRR", summary["retrieval"]["MRR"])]
    for k in TOPK_LIST:
        lines.append((f"hit@{k}", summary["retrieval"].get(f"hit@{k}", 0)))
    for j, st in summary.get("answer", {}).items():
        jok = st["correct"] + st["partial"] + st["incorrect"]
        lines += [("", None),
                  (f"—— 答案准确率 [{j}]（{LLM_JUDGES[j]['model']}）——", None),
                  ("完全正确", f'{st["correct"]}（{100*st["correct"]/jok:.1f}%）' if jok else "0"),
                  ("部分正确", f'{st["partial"]}（{100*st["partial"]/jok:.1f}%）' if jok else "0"),
                  ("完全不正确", f'{st["incorrect"]}（{100*st["incorrect"]/jok:.1f}%）' if jok else "0"),
                  ("未答对（部分+完全不正确）", f'{st["partial"] + st["incorrect"]}（'
                   f'{100*(st["partial"] + st["incorrect"])/jok:.1f}%）' if jok else "0"),
                  ("加权分（完全=1，部分=0.5）", f'{st["weighted_score"]:.1f} / {jok}'),
                  ("裁判失败", st["judge_fail"])]
    if "judge_agreement" in summary:
        ag = summary["judge_agreement"]
        lines += [("", None), ("双裁判一致率", f'{ag["pct"]}%（{ag["agree"]}/{ag["total"]}）')]
    for i, (label, val) in enumerate(lines, 1):
        c1, c2 = ws.cell(i, 1, _t(label)), ws.cell(i, 2, _t(val) if val is not None else None)
        if val is None and label:
            c1.font = title_font if i == 1 else head_font
        if label.startswith("hit@"):
            c2.number_format = "0.0%"
        if label == "MRR":
            c2.number_format = "0.0000"
        if label.startswith("未答对"):
            c1.font = Font(bold=True, color="C00000")
            c2.font = Font(bold=True, color="C00000")
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 40

    # ---- sheet2 未答对清单 ----
    ws_att = wb.create_sheet("未答对清单")
    att_headers = ["序号", "问题", "状态", "测试时间", "参考答案", "系统回答", "首次命中排名"]
    for j in judge_keys:
        att_headers += [f"{judge_name(j)}评级", f"{judge_name(j)}理由"]
    ws_att.append(att_headers)
    for cell in ws_att[1]:
        cell.font = head_font
    att_rows = [r for r in rows
                if r.get("status") != "ok" or worst_grade(r) in ("partial", "incorrect")]
    att_rows.sort(key=lambda r: ({None: 2, "partial": 1, "incorrect": 0}
                                 .get(worst_grade(r) if r.get("status") == "ok" else None, 2), r["qid"]))
    if not att_rows:
        ws_att.append(["本次无未答对题目"])
    for r in att_rows:
        rank = r.get("first_hit_rank")
        vals = [r["qid"], _t(r["question"]),
                "正常" if r["status"] == "ok" else "收集失败",
                _t(r.get("tested_at", "")),
                _t(r.get("ref_answer", "")), _t(r.get("rag_answer", "")),
                rank if rank is not None else ("未命中" if r["status"] == "ok" else "—")]
        for j in judge_keys:
            g = GRADE_CN.get(r.get(f"grade_{j}"), r.get(f"grade_{j}", "—"))
            vals += [g, _t(r.get(f"reason_{j}", ""))]
        ws_att.append(vals)
        wg = worst_grade(r) if r.get("status") == "ok" else None
        fill = row_fill.get(wg) if wg else None
        for col, v in enumerate(vals, 1):
            cell = ws_att.cell(ws_att.max_row, col)
            h = att_headers[col - 1]
            if h in ("参考答案", "系统回答") or h.endswith("理由"):
                cell.alignment = wrap
            if h.endswith("评级") and v in grade_fill:
                cell.fill = grade_fill[v]
            elif fill:
                cell.fill = fill
            if h == "首次命中排名" and v == "未命中":
                cell.font = Font(color="C00000", bold=True)
    att_widths = [6, 34, 8, 19, 38, 38, 11] + [10, 32] * len(judge_keys)
    for i, w in enumerate(att_widths, 1):
        ws_att.column_dimensions[get_column_letter(i)].width = w
    ws_att.freeze_panes = "A2"

    # ---- sheet3 每题明细 ----
    ws2 = wb.create_sheet("每题明细")
    headers = ["序号", "问题", "状态", "测试时间", "参考答案", "系统回答", "标准来源目录",
               "top1召回文件", "首次命中排名", "MRR", "命中详情"]
    for j in judge_keys:
        headers += [f"{judge_name(j)}评级", f"{judge_name(j)}理由"]
    if len(judge_keys) == 2:
        headers.append("双裁判一致")
    ws2.append(headers)
    for cell in ws2[1]:
        cell.font = head_font
    for r in rows:
        rank = r.get("first_hit_rank")
        hit_detail = ",".join(f"@{k}:{r[f'hit@{k}']}" for k in TOPK_LIST) if "hit@1" in r else ""
        vals = [r["qid"], _t(r["question"]),
                "正常" if r["status"] == "ok" else "收集失败",
                _t(r.get("tested_at", "")),
                _t(r.get("ref_answer", "")), _t(r.get("rag_answer", "")),
                _t(r.get("gt_source_dir", "")), _t(r.get("top1_source_file", "")),
                rank if rank is not None else "未命中",
                round(r["mrr"], 4) if "mrr" in r else None,
                hit_detail]
        for j in judge_keys:
            g = GRADE_CN.get(r.get(f"grade_{j}"), r.get(f"grade_{j}", "—"))
            vals += [g, _t(r.get(f"reason_{j}", ""))]
        if len(judge_keys) == 2:
            gs = [r.get(f"grade_{j}") for j in judge_keys]
            vals.append("—" if None in gs or "judge_fail" in gs
                        else ("一致" if gs[0] == gs[1] else "不一致"))
        ws2.append(vals)
        row_idx = ws2.max_row
        fill = row_fill.get(worst_grade(r))
        for col, v in enumerate(vals, 1):
            cell = ws2.cell(row_idx, col)
            if headers[col - 1] in ("参考答案", "系统回答", "标准来源目录", "top1召回文件") \
                    or headers[col - 1].endswith("理由"):
                cell.alignment = wrap
            if headers[col - 1].endswith("评级") and v in grade_fill:
                cell.fill = grade_fill[v]
            elif fill:
                cell.fill = fill
            if headers[col - 1] == "首次命中排名" and v == "未命中":
                cell.font = Font(color="C00000", bold=True)
    widths = [6, 32, 8, 19, 36, 36, 28, 28, 11, 8, 16] + [10, 30] * len(judge_keys)
    if len(judge_keys) == 2:
        widths.append(10)
    for i, w in enumerate(widths, 1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    ws2.freeze_panes = "A2"

    wb.save(path)


def write_diag(rows: list, judge_keys: list, path: str, note: str):
    """错题诊断报告：环节汇总 + 每题完整档案（含20个召回块明细）"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    green = PatternFill("solid", fgColor="C6EFCE")
    yellow = PatternFill("solid", fgColor="FFEB9C")
    red = PatternFill("solid", fgColor="FFC7CE")
    gray = PatternFill("solid", fgColor="D9D9D9")
    head_font = Font(bold=True)
    wrap = Alignment(wrap_text=True, vertical="top")

    def label_fill(label):
        if "检索环节" in label or "收集失败" in label:
            return red
        if "生成环节" in label or "检索排序" in label:
            return yellow
        if "全对" in label:
            return green
        return gray

    wb = Workbook()

    # ---- 环节汇总 ----
    ws = wb.active
    ws.title = "环节汇总"
    ws.append([f"共{len(rows)}题", note])
    ws.append(["序号", "问题", "环节判定", "首次命中排名", "top1召回文件"]
              + [f"{judge_name(j)}评级" for j in judge_keys])
    for cell in ws[2]:
        cell.font = head_font
    for r in rows:
        rank = r.get("first_hit_rank")
        ws.append([r["qid"], _t(r["question"])[:60], r["label"],
                   rank if rank is not None else "未命中",
                   _t(r.get("top1_source_file", ""))]
                  + [GRADE_CN.get(r.get(f"grade_{j}"), r.get(f"grade_{j}", "—"))
                     for j in judge_keys])
        cell = ws.cell(ws.max_row, 3)
        cell.fill = label_fill(r["label"])
        cell.alignment = wrap
        if rank is None and r.get("status") == "ok":
            ws.cell(ws.max_row, 4).font = Font(color="C00000", bold=True)
    for i, w in enumerate([6, 40, 42, 11, 30] + [10] * len(judge_keys), 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A3"

    # ---- 每题档案 ----
    for r in rows:
        worst = worst_of(r, judge_keys)
        sheet_name = f'q{r["qid"]:03d}_{GRADE_CN.get(worst, "无判定")}'
        qs = wb.create_sheet(sheet_name[:31])
        info = [
            ("问题", r["question"]),
            ("qid / 测试时间 / 环节判定", f'{r["qid"]} / {r.get("tested_at", "")} / {r["label"]}'),
            ("标准来源目录", r.get("source_dir", "")),
            ("PDF页面来源", r.get("pages", "")),
            ("参考答案", r.get("answer", "")),
            ("原文依据", r.get("evidence", "")),
            ("系统最终回答", r.get("rag_answer", "") or f'（收集失败：{r.get("error", "")}）'),
        ]
        for j in judge_keys:
            info.append((f'{judge_name(j)}评级', GRADE_CN.get(r.get(f"grade_{j}"),
                                                             r.get(f"grade_{j}", "—"))))
            info.append((f'{judge_name(j)}理由', r.get(f"reason_{j}", "")))
        rank = r.get("first_hit_rank")
        info.append(("首次命中排名", rank if rank is not None else "未命中"))
        info.append(("top1召回文件", r.get("top1_source_file", "")))
        for i, (k, v) in enumerate(info, 1):
            a, b = qs.cell(i, 1, _t(k)), qs.cell(i, 2, _t(v))
            a.font = head_font
            b.alignment = wrap
        start = len(info) + 2
        headers = ["排名", "命中标准目录", "被答案引用", "source_type", "score",
                   "rerank_score", "文件名", "内容预览（content_preview）"]
        for c, h in enumerate(headers, 1):
            qs.cell(start, c, h).font = head_font
        cit_set = set(r.get("citations", []))
        for c in r.get("chunks", []):
            hit = doc_match(r["source_dir"], c.get("source_file", ""))
            cited = c.get("source_file", "") in cit_set
            row_i = qs.max_row + 1
            vals = [c.get("index"), "是" if hit else "", "是" if cited else "",
                    _t(c.get("source_type", "")), c.get("score"), c.get("rerank_score"),
                    _t(c.get("source_file", "")), _t(c.get("content_preview", ""))]
            for col, v in enumerate(vals, 1):
                qs.cell(row_i, col, v)
            qs.cell(row_i, 2).fill = green if hit else gray
            qs.cell(row_i, 3).fill = green if cited else gray
            qs.cell(row_i, 8).alignment = wrap
            if hit:
                qs.cell(row_i, 1).font = Font(bold=True, color="006100")
        for i, w in enumerate([6, 11, 11, 11, 9, 12, 34, 80], 1):
            qs.column_dimensions[get_column_letter(i)].width = w
        qs.freeze_panes = f"A{start + 1}"

    wb.save(path)


# --------------------------- 主流程 ---------------------------
def main():
    ap = argparse.ArgumentParser(description="xlsx一步到位RAG评估（独立脚本）")
    ap.add_argument("xlsx", help="问答数据集xlsx路径")
    ap.add_argument("--limit", type=int, default=0, help="只跑前N题（冒烟用）")
    ap.add_argument("--resume", type=str, default="", metavar="RUN_DIR",
                    help="续跑指定批次目录；缺省新建批次")
    ap.add_argument("--judges", type=str, default="deepseek,qwen",
                    help="裁判列表逗号分隔（deepseek/qwen）")
    args = ap.parse_args()
    judge_keys = [j.strip() for j in args.judges.split(",") if j.strip()]
    for j in judge_keys:
        if j not in LLM_JUDGES:
            sys.exit(f"未知裁判: {j}，可选: {','.join(LLM_JUDGES)}")

    gt_items = parse_xlsx(args.xlsx)
    if args.limit:
        gt_items = gt_items[: args.limit]
    n_total = len(gt_items)

    if args.resume:
        run_dir = args.resume.rstrip("/\\")
        if not os.path.isdir(os.path.join(run_dir, "eval_raw")):
            sys.exit(f"批次目录无效（其下无eval_raw）: {run_dir}")
    else:
        run_dir = os.path.join(RUNS_ROOT, time.strftime("%Y%m%d_%H%M%S"))
    raw_dir = os.path.join(run_dir, "eval_raw")
    judge_dir = os.path.join(run_dir, "judge_raw")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(judge_dir, exist_ok=True)
    run_started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"测试批次: {run_dir}（开始于 {run_started}，共{n_total}题）")

    # -------- 1 收集 --------
    session = requests.Session()
    session.headers["Content-Type"] = "application/json"
    done = skip = fail = 0
    for i, item in enumerate(gt_items, 1):
        qid = item["qid"]
        if is_collected(qid, raw_dir):
            skip += 1
            continue
        print(f"[{i}/{n_total}] qid={qid} 收集：{item['question'][:40]}", flush=True)
        rec = collect_one(session, qid, item["question"], raw_dir)
        if rec["success"]:
            done += 1
            print(f"      成功 {rec['cost_ms']}ms", flush=True)
        else:
            fail += 1
            print(f"      失败：{rec['error']}", flush=True)
        time.sleep(SLEEP_SEC)
    print(f"收集结束：新收集 {done}，跳过 {skip}，失败 {fail}")
    if fail:
        print(f"（失败题可 --resume {run_dir} 续跑重试）")

    # -------- 2 召回指标 --------
    print(f"\n===== 召回评估（MRR + hit@{'/'.join(map(str, TOPK_LIST))}）=====")
    rows, collect_fail, doc_unmatched = [], 0, 0
    for item in gt_items:
        qid = item["qid"]
        try:
            with open(os.path.join(raw_dir, f"{qid:04d}.json"), encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            rec = {"success": False, "error": "文件不存在"}
        if not rec.get("success"):
            collect_fail += 1
            rows.append({"qid": qid, "question": item["question"], "status": "collect_fail",
                         "tested_at": "", "ref_answer": item["answer"], "rag_answer": "",
                         "gt_source_dir": item["source_dir"], "top1_source_file": "",
                         "error": rec.get("error", "")})
            continue
        chunks = extract_chunks(rec["response"])
        m = retrieval_metrics(item, chunks)
        if m["first_hit_rank"] is None:
            doc_unmatched += 1
        rows.append({"qid": qid, "question": item["question"], "status": "ok",
                     "tested_at": rec.get("collected_at", ""),
                     "ref_answer": item["answer"], "rag_answer": extract_answer(rec["response"]),
                     "gt_source_dir": item["source_dir"],
                     "top1_source_file": chunks[0].get("source_file", "") if chunks else "",
                     "n_chunks": len(chunks), **m})
    ok_rows = [r for r in rows if r["status"] == "ok"]
    n_ok = len(ok_rows)
    mrr = sum(r["mrr"] for r in ok_rows) / n_ok if n_ok else 0.0
    if n_ok:
        print(f"有效题数 {n_ok}（收集失败 {collect_fail}）\nMRR: {mrr:.4f}")
        for k in TOPK_LIST:
            c = sum(r[f"hit@{k}"] for r in ok_rows)
            print(f"hit@{k:<2}: {pct(c, n_ok)}  ({c}/{n_ok})")
    else:
        print("无有效数据")

    # -------- 3 双裁判 --------
    print(f"\n===== 答案三档评估（裁判: {','.join(judge_keys)}）=====")
    clients = {}

    def get_client(j):
        if j not in clients:
            import openai
            clients[j] = openai.OpenAI(base_url=LLM_JUDGES[j]["base_url"], api_key="none")
        return clients[j]

    gt_map = {g["qid"]: g for g in gt_items}
    judge_stats = {}
    for j in judge_keys:
        cnt = {"correct": 0, "partial": 0, "incorrect": 0}
        jfail = 0
        for r in rows:
            if r["status"] != "ok":
                continue
            cached = load_judged(r["qid"], j, judge_dir)
            if cached:
                result = cached
            else:
                result = judge_one(get_client(j), LLM_JUDGES[j], gt_map[r["qid"]], r["rag_answer"])
                with open(judge_path(r["qid"], j, judge_dir), "w", encoding="utf-8") as f:
                    json.dump({"qid": r["qid"], "judge": j, **result}, f, ensure_ascii=False, indent=1)
                print(f"qid={r['qid']} {j}: {result.get('grade', 'ERROR')}", flush=True)
            if result.get("success"):
                cnt[result["grade"]] += 1
                r[f"grade_{j}"] = result["grade"]
                r[f"reason_{j}"] = result["reason"]
            else:
                jfail += 1
            r.setdefault(f"grade_{j}", "judge_fail")
            r.setdefault(f"reason_{j}", result.get("error", ""))
        judge_stats[j] = {**cnt, "fail": jfail}

    # -------- 4 汇总输出 --------
    print("\n===== 汇总 =====")
    summary = {
        "run_id": os.path.basename(run_dir), "run_dir": run_dir, "xlsx": args.xlsx,
        "started_at": run_started, "rag_url": RAG_URL, "payload": BASE_PAYLOAD,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_questions": n_total, "n_valid": n_ok, "n_collect_fail": collect_fail,
        "n_doc_unmatched": doc_unmatched,
        "retrieval": {"MRR": round(mrr, 4)}, "answer": {},
    }
    for k in TOPK_LIST:
        summary["retrieval"][f"hit@{k}"] = round(sum(r[f"hit@{k}"] for r in ok_rows) / n_ok, 4) if n_ok else 0
    for j, st in judge_stats.items():
        jok = st["correct"] + st["partial"] + st["incorrect"]
        print(f"[{j}] 完全正确 {st['correct']} ({pct(st['correct'], jok)})  "
              f"部分正确 {st['partial']} ({pct(st['partial'], jok)})  "
              f"完全不正确 {st['incorrect']} ({pct(st['incorrect'], jok)})  "
              f"加权分 {st['correct'] + 0.5 * st['partial']:.1f}/{jok}  (裁判失败 {st['fail']})")
        summary["answer"][j] = {
            "correct": st["correct"], "partial": st["partial"], "incorrect": st["incorrect"],
            "not_correct": st["partial"] + st["incorrect"], "judge_fail": st["fail"],
            "weighted_score": round(st["correct"] + 0.5 * st["partial"], 1),
            "correct_pct": round(100 * st["correct"] / jok, 1) if jok else 0,
        }
    if len(judge_keys) == 2:
        both = [r for r in ok_rows
                if all(r.get(f"grade_{j}") not in (None, "judge_fail") for j in judge_keys)]
        agree = sum(1 for r in both if r[f"grade_{judge_keys[0]}"] == r[f"grade_{judge_keys[1]}"])
        print(f"双裁判一致率: {agree}/{len(both)} = {pct(agree, len(both))}")
        summary["judge_agreement"] = {"agree": agree, "total": len(both),
                                      "pct": round(100 * agree / len(both), 1) if both else 0}
    for r in rows:
        gs = [r.get(f"grade_{j}") for j in judge_keys if r.get(f"grade_{j}") in GRADE_ORDER]
        if gs:
            r["worst_grade"] = max(gs, key=lambda g: GRADE_ORDER[g])
    bad_rows = [r for r in ok_rows if r.get("worst_grade") in ("partial", "incorrect")]
    summary["n_not_fully_correct"] = len(bad_rows)
    print(f"未答对需关注: {len(bad_rows)} 题")
    if doc_unmatched:
        print(f"注意：{doc_unmatched} 题top20未命中来源目录（明细见summary.json的unmatched_doc）")
        summary["unmatched_doc"] = [
            {"qid": r["qid"], "gt_source_dir": r["gt_source_dir"], "top1_source_file": r["top1_source_file"]}
            for r in ok_rows if r["first_hit_rank"] is None]

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    fields = (["qid", "question", "status", "tested_at", "ref_answer", "rag_answer",
               "gt_source_dir", "top1_source_file", "n_chunks", "first_hit_rank", "mrr"]
              + [f"hit@{k}" for k in TOPK_LIST]
              + [f"{x}_{j}" for j in judge_keys for x in ("grade", "reason")]
              + ["worst_grade"])
    with open(os.path.join(run_dir, "detail.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_xlsx(summary, rows, judge_keys, os.path.join(run_dir, "eval_report.xlsx"))
    print(f"输出: {run_dir}/summary.json, detail.csv, eval_report.xlsx")

    # -------- 5 错题环节诊断 --------
    diag_rows = load_run_rows(run_dir, gt_map, set(), judge_keys, with_fail=False)
    if diag_rows:
        write_diag(diag_rows, judge_keys, os.path.join(run_dir, "diagnose.xlsx"),
                   f"{os.path.basename(run_dir)} 错误题 {len(diag_rows)} 题")
        dist = Counter(r["label"].split("：")[0].split("｜")[0] for r in diag_rows)
        print("\n===== 错误环节分布 =====")
        for k, v in dist.most_common():
            print(f"  {k}: {v}题")
        print(f"输出: {run_dir}/diagnose.xlsx")
    else:
        print("\n没有需要诊断的错题")

    print(f"\n全部完成，结果目录: {run_dir}/")


if __name__ == "__main__":
    main()
