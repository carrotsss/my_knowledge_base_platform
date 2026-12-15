#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 全链路评估：召回（MRR + hit@k）+ 答案三档准确率（双裁判）

每次运行都是独立的新测试批次（不读旧批次数据，接口更新后重跑即得新结果），
按时间戳建目录：eval_runs/{YYYYmmdd_HHMMSS}/

在服务器上运行（需 requests + openai，出xlsx需 openpyxl）：
    python evaluate.py                    # 新批次全流程：收集 -> 召回评估 -> 双裁判 -> 汇总
    python evaluate.py --limit 3          # 冒烟测试：只跑前3题
    python evaluate.py --resume eval_runs/20260827_1045
                                          # 中断续跑：只复用该批次已收数据/已判题
    python evaluate.py --resume eval_runs/20260827_1045 --skip-collect
                                          # 只用该批次数据重新出报告（本地补生成xlsx也用这个）

产物（均在批次目录 eval_runs/{时间戳}/ 下）：
    eval_raw/0001.json ...          每题RAG原始返回（含收集时间）
    judge_raw/0001_deepseek.json    每题每裁判的判定
    summary.json                    汇总指标（含批次时间、接口地址、请求参数）
    detail.csv                      每题明细（含测试时间）
    eval_report.xlsx                人读报告（评估汇总 + 每题明细带颜色标注）
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata

import requests

# Windows控制台GBK兜底，服务器上无副作用
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ========================== 配置区 ==========================
RAG_URL = "http://172.28.106.163:8000/api/flow-agent/chat/debug"
GROUND_TRUTH_FILE = "ground_truth.json"

LLM_JUDGES = {
    "deepseek": {"model": "DeepSeek-V4-Flash", "base_url": "http://10.20.2.11:8004/v1/",
                 "extra_body": {"chat_template_kwargs": {"thinking": False}}},
    "qwen": {"model": "Qwen3.6-27B-FP8", "base_url": "http://10.20.2.11:8006/v1/",
             # qwen系列关思考是 enable_thinking，不是 thinking
             "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
}

BASE_PAYLOAD = {
    "session_id": "__default__",
    "top_k": 20,
    "sources": ["vector", "es", "graph_rag"],
    "collection_name": "all_semantic_chunks_1024",
    "es_mode": "father",
    "es_father_index": "",
    "es_fine_index": "",
    "graph_workspace": "policies",
    "enable_sub_queries": False,
}

TOPK_LIST = [1, 3, 5, 10, 20]
RAG_TIMEOUT = 180
RAG_RETRY = 2          # 单题收集失败重试次数
LLM_TIMEOUT = 120
LLM_RETRY = 3
SLEEP_SEC = 1.2

RUNS_ROOT = "eval_runs"
# ============================================================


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


# --------------------------- 指标 ---------------------------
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


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "-"


# --------------------- xlsx报告 ---------------------
_XLSX_CLEAN = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
GRADE_CN = {"correct": "完全正确", "partial": "部分正确", "incorrect": "完全不正确",
            "judge_fail": "裁判失败"}


def _t(v):
    """转str并剔除openpyxl不支持的ASCII控制字符"""
    return _XLSX_CLEAN.sub("", str(v)) if v is not None else ""


def write_xlsx(summary: dict, rows: list, judge_keys: list, path: str):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    grade_fill = {"完全正确": PatternFill("solid", fgColor="C6EFCE"),
                  "部分正确": PatternFill("solid", fgColor="FFEB9C"),
                  "完全不正确": PatternFill("solid", fgColor="FFC7CE"),
                  "裁判失败": PatternFill("solid", fgColor="D9D9D9")}
    head_font = Font(bold=True)
    title_font = Font(bold=True, size=13)
    wrap = Alignment(wrap_text=True, vertical="top")

    wb = Workbook()

    # ---- sheet1 汇总 ----
    ws = wb.active
    ws.title = "评估汇总"
    n_ok, n_total = summary["n_valid"], summary["n_questions"]
    lines = [("RAG评估汇总", None),
             ("测试批次", summary.get("run_id", "")),
             ("开始时间", summary.get("started_at", "")),
             ("报告生成时间", summary["generated_at"]),
             ("RAG接口", summary.get("rag_url", "")),
             ("题目数", n_total),
             ("有效题数", f'{n_ok}（收集失败 {summary["n_collect_fail"]}）'),
             ("top20未命中来源目录", summary["n_doc_unmatched"]),
             ("", None),
             ("—— 召回指标 ——", None),
             ("MRR", summary["retrieval"]["MRR"])]
    for k in TOPK_LIST:
        v = summary["retrieval"].get(f"hit@{k}", 0)
        lines.append((f"hit@{k}", v))
    for j, st in summary.get("answer", {}).items():
        jok = st["correct"] + st["partial"] + st["incorrect"]
        lines += [("", None),
                  (f"—— 答案准确率 [{j}]（{LLM_JUDGES[j]['model']}）——", None),
                  ("完全正确", f'{st["correct"]}（{100*st["correct"]/jok:.1f}%）' if jok else "0"),
                  ("部分正确", f'{st["partial"]}（{100*st["partial"]/jok:.1f}%）' if jok else "0"),
                  ("完全不正确", f'{st["incorrect"]}（{100*st["incorrect"]/jok:.1f}%）' if jok else "0"),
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
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 40

    # ---- sheet2 每题明细 ----
    ws2 = wb.create_sheet("每题明细")
    headers = ["序号", "问题", "状态", "测试时间", "参考答案", "系统回答", "标准来源目录",
               "top1召回文件", "首次命中排名", "MRR", "命中详情"]
    for j in judge_keys:
        name = "DS" if j == "deepseek" else j
        headers += [f"{name}评级", f"{name}理由"]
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
        grade_cols = []
        for j in judge_keys:
            g = GRADE_CN.get(r.get(f"grade_{j}"), r.get(f"grade_{j}", "—"))
            grade_cols += [g, _t(r.get(f"reason_{j}", ""))]
        vals += grade_cols
        if len(judge_keys) == 2:
            gs = [r.get(f"grade_{j}") for j in judge_keys]
            vals.append("—" if None in gs or "judge_fail" in gs
                        else ("一致" if gs[0] == gs[1] else "不一致"))
        ws2.append(vals)
        row_idx = ws2.max_row
        for col, v in enumerate(vals, 1):
            cell = ws2.cell(row_idx, col)
            if headers[col - 1] in ("参考答案", "系统回答", "标准来源目录", "top1召回文件") \
                    or headers[col - 1].endswith("理由"):
                cell.alignment = wrap
            if headers[col - 1].endswith("评级") and v in grade_fill:
                cell.fill = grade_fill[v]
            if headers[col - 1] == "首次命中排名" and v == "未命中":
                cell.font = Font(color="C00000", bold=True)
    widths = [6, 32, 8, 19, 36, 36, 28, 28, 11, 8, 16] + [10, 30] * len(judge_keys)
    if len(judge_keys) == 2:
        widths.append(10)
    for i, w in enumerate(widths, 1):
        ws2.column_dimensions[get_column_letter(i)].width = w
    ws2.freeze_panes = "A2"

    wb.save(path)


# --------------------------- 主流程 ---------------------------
def main():
    ap = argparse.ArgumentParser(description="RAG全链路评估")
    ap.add_argument("--limit", type=int, default=0, help="只跑前N题（0=全部）")
    ap.add_argument("--skip-collect", action="store_true", help="跳过收集阶段")
    ap.add_argument("--judges", type=str, default="deepseek,qwen",
                    help="裁判列表逗号分隔，可选 deepseek/qwen")
    ap.add_argument("--resume", type=str, default="", metavar="RUN_DIR",
                    help="续跑指定批次目录（如 eval_runs/20260827_1045）；缺省新建批次")
    args = ap.parse_args()
    judge_keys = [j.strip() for j in args.judges.split(",") if j.strip()]
    for j in judge_keys:
        if j not in LLM_JUDGES:
            sys.exit(f"未知裁判: {j}，可选: {','.join(LLM_JUDGES)}")

    with open(GROUND_TRUTH_FILE, encoding="utf-8") as f:
        gt_items = json.load(f)
    if args.limit:
        gt_items = gt_items[: args.limit]
    n_total = len(gt_items)

    # 批次目录：默认按时间戳新建（每次都是全新测试）；--resume 沿用旧批次续跑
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
    print(f"测试批次: {run_dir}（开始于 {run_started}）")
    if args.skip_collect and not args.resume:
        sys.exit("--skip-collect 需配合 --resume 使用（新批次必须先收集）")

    # -------- 阶段1：收集 --------
    if not args.skip_collect:
        print(f"===== 阶段1 收集（{n_total}题）=====")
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
            print(f"（失败的题用 --resume {run_dir} 重跑会自动重试）")

    # -------- 阶段2：加载数据 + 召回评估 --------
    print(f"\n===== 阶段2 召回评估（MRR + hit@{'/'.join(map(str, TOPK_LIST))}）=====")
    rows = []
    collect_fail = doc_unmatched = 0
    for item in gt_items:
        qid = item["qid"]
        try:
            with open(collect_path(qid, raw_dir), encoding="utf-8") as f:
                rec = json.load(f)
        except Exception:
            rec = {"success": False, "error": "文件不存在"}
        if not rec.get("success"):
            collect_fail += 1
            rows.append({"qid": qid, "question": item["question"], "status": "collect_fail",
                         "tested_at": "", "ref_answer": item["answer"], "rag_answer": "",
                         "gt_source_dir": item["source_dir"],
                         "top1_source_file": "", "error": rec.get("error", "")})
            continue
        chunks = extract_chunks(rec["response"])
        answer = extract_answer(rec["response"])
        m = retrieval_metrics(item, chunks)
        if m["first_hit_rank"] is None:
            doc_unmatched += 1
        rows.append({"qid": qid, "question": item["question"], "status": "ok",
                     "tested_at": rec.get("collected_at", ""),
                     "ref_answer": item["answer"], "rag_answer": answer,
                     "gt_source_dir": item["source_dir"],
                     "top1_source_file": chunks[0].get("source_file", "") if chunks else "",
                     "n_chunks": len(chunks), **m})

    ok_rows = [r for r in rows if r["status"] == "ok"]
    n_ok = len(ok_rows)
    if n_ok:
        mrr = sum(r["mrr"] for r in ok_rows) / n_ok
        print(f"有效题数 {n_ok}（收集失败 {collect_fail}）")
        print(f"MRR: {mrr:.4f}")
        for k in TOPK_LIST:
            c = sum(r[f"hit@{k}"] for r in ok_rows)
            print(f"hit@{k:<2}: {pct(c, n_ok)}  ({c}/{n_ok})")
    else:
        mrr = 0.0
        print("无有效数据，无法计算召回指标")

    # -------- 阶段3：双裁判答案评估 --------
    print(f"\n===== 阶段3 答案三档评估（裁判: {','.join(judge_keys)}）=====")
    # 懒加载：全部命中缓存时不依赖openai（本地补生成报告也能跑）
    clients = {}

    def get_client(j: str):
        if j not in clients:
            import openai
            clients[j] = openai.OpenAI(base_url=LLM_JUDGES[j]["base_url"], api_key="none")
        return clients[j]
    judge_stats = {}
    for j in judge_keys:
        cnt = {"correct": 0, "partial": 0, "incorrect": 0}
        jfail = 0
        for i, r in enumerate(rows, 1):
            if r["status"] != "ok":
                continue
            cached = load_judged(r["qid"], j, judge_dir)
            if cached:
                result = cached
            else:
                item = next(g for g in gt_items if g["qid"] == r["qid"])
                result = judge_one(get_client(j), LLM_JUDGES[j], item, r["rag_answer"])
                with open(judge_path(r["qid"], j, judge_dir), "w", encoding="utf-8") as f:
                    json.dump({"qid": r["qid"], "judge": j, **result}, f, ensure_ascii=False, indent=1)
                print(f"[{i}/{len(rows)}] qid={r['qid']} {j}: "
                      f"{result.get('grade', 'ERROR ' + result.get('error', '')[:60])}", flush=True)
            if result.get("success"):
                cnt[result["grade"]] += 1
                r[f"grade_{j}"] = result["grade"]
                r[f"reason_{j}"] = result["reason"]
            else:
                jfail += 1
            r.setdefault(f"grade_{j}", "judge_fail")
            r.setdefault(f"reason_{j}", result.get("error", ""))
        judge_stats[j] = {**cnt, "fail": jfail}

    # -------- 阶段4：汇总输出 --------
    print("\n===== 汇总 =====")
    summary = {
        "run_id": os.path.basename(run_dir),
        "run_dir": run_dir,
        "started_at": run_started,
        "rag_url": RAG_URL,
        "payload": BASE_PAYLOAD,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_questions": n_total,
        "n_valid": n_ok,
        "n_collect_fail": collect_fail,
        "n_doc_unmatched": doc_unmatched,
        "retrieval": {"MRR": round(mrr, 4)},
        "answer": {},
    }
    for k in TOPK_LIST:
        summary["retrieval"][f"hit@{k}"] = round(sum(r[f"hit@{k}"] for r in ok_rows) / n_ok, 4) if n_ok else 0

    for j, st in judge_stats.items():
        jok = st["correct"] + st["partial"] + st["incorrect"]
        print(f"[{j}] 完全正确 {st['correct']} ({pct(st['correct'], jok)})  "
              f"部分正确 {st['partial']} ({pct(st['partial'], jok)})  "
              f"完全不正确 {st['incorrect']} ({pct(st['incorrect'], jok)})  "
              f"加权分 {st['correct'] + 0.5 * st['partial']:.1f}/{jok}  "
              f"(裁判失败 {st['fail']})")
        summary["answer"][j] = {
            "correct": st["correct"], "partial": st["partial"], "incorrect": st["incorrect"],
            "judge_fail": st["fail"],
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

    if doc_unmatched:
        print(f"\n注意：{doc_unmatched} 题在top20中无任何块命中来源目录（可能真没召回，也可能文件名对不上），")
        print(f"明细见 {run_dir}/summary.json 的 unmatched_doc 列表，建议人工抽查")
        summary["unmatched_doc"] = [
            {"qid": r["qid"], "gt_source_dir": r["gt_source_dir"], "top1_source_file": r["top1_source_file"]}
            for r in ok_rows if r["first_hit_rank"] is None]

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    fields = (["qid", "question", "status", "tested_at", "ref_answer", "rag_answer",
               "gt_source_dir", "top1_source_file", "n_chunks", "first_hit_rank", "mrr"]
              + [f"hit@{k}" for k in TOPK_LIST]
              + [f"{x}_{j}" for j in judge_keys for x in ("grade", "reason")])
    with open(os.path.join(run_dir, "detail.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    try:
        write_xlsx(summary, rows, judge_keys, os.path.join(run_dir, "eval_report.xlsx"))
    except ImportError:
        print(f"（未安装openpyxl，跳过xlsx；把 {run_dir} 带回本地后"
              " --resume 该目录 --skip-collect 可补生成）")
    print(f"\n输出（批次 {summary['run_id']}）：")
    print(f"  {run_dir}/summary.json")
    print(f"  {run_dir}/detail.csv")
    print(f"  {run_dir}/eval_report.xlsx")


if __name__ == "__main__":
    main()
