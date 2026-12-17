# -*- coding: utf-8 -*-
"""
intent_gguf_eval.py —— 端侧 GGUF 的意图解析回归（XingChen-AGI 手机助手意图集）
=============================================================================

测什么
------
「用户一句话 → {category, args}」。不是 ASR，是 ASR 下游那一层：意图识别 + 槽位抽取。
数据集：testdata/xingchen/（XingChen-AGI，智能手机助手域，4685 条、247 个意图、147 个参数名）。

为什么不是"把 247 类 schema 全塞进 prompt"
------------------------------------------
端侧上下文只有 1024 token、prompt 预算约 300 token（见 README 的端侧约束），
247 类 schema 展开约 2000+ token，塞不下。所以默认走**两段式**，这也是端侧唯一能落地的形态：

    用户文本 --(字符 bigram 召回 top-k)--> k 个候选意图 + 其他意图
             --(0.5B 模型在候选里选 + 抽参数)--> {category, args}

`--mode full` 保留全量 schema 的跑法，用来测"如果上下文够，模型上限在哪"，别当端侧指标看。

关键指标
--------
  * shortlist_recall : 召回阶段把正确意图放进候选的比例 —— 这是**准确率天花板**，比模型准确率更重要
  * intent_acc       : 最终意图选对的比例（含"其他意图"这一类）
  * cond_acc         : 候选里有正确答案时，模型选对的比率（衡量模型本身）
  * arg_f1           : 槽位 micro F1（字段名 + 值都对才算对）
  * reject_recall / false_reject : 该拒识的拒了 / 不该拒识却拒了
  * EM               : category + args 完全正确的比例

用法
----
  # 冒烟（16 条，验证链路）
  py scripts/intent_gguf_eval.py --limit 16

  # 正式跑（默认 400 条，按意图分层抽样）
  py scripts/intent_gguf_eval.py --limit 400 --save-baseline testdata/xingchen/intent_baseline_v1.json

  # 回归对比
  py scripts/intent_gguf_eval.py --baseline testdata/xingchen/intent_baseline_v1.json

依赖：只需要 llama-server.exe（仓库里已有）+ Python 标准库，不需要 pandas / onnxruntime。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_DATASET = os.path.join(REPO_ROOT, "testdata", "xingchen",
                              "intent_recognition_intelligent_phone_dataset.json")
DEFAULT_SCHEMA = os.path.join(REPO_ROOT, "testdata", "xingchen", "intent_schema_phone.json")
DEFAULT_GGUF = os.path.join(REPO_ROOT, ".local", "learning", "05-llama-bench", "qwen.gguf")
DEFAULT_SERVER = os.path.join(REPO_ROOT, ".local", "learning", "05-llama-bench", "bin", "llama-server.exe")
DEFAULT_PORT = 8099
OTHER = "其他意图"


# ----------------------------------------------------------------------------
# 1. 数据与 schema
# ----------------------------------------------------------------------------
def load_schema(path: str) -> list[dict]:
    """schema 是 [{"category": ..., "args":[{"name": ...}, ...]}, ...]，参数描述为空是正常情况。"""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out = []
    for item in raw:
        out.append({
            "category": item["category"],
            "args": [a["name"] for a in (item.get("args") or [])],
        })
    return out


def load_dataset(path: str) -> list[dict]:
    """dataset 的 output 是**字符串**，里面才是 [{category,args:[{k:v}]}] 的 JSON，要二次解析。"""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    rows = []
    for i, item in enumerate(raw):
        out = item.get("output")
        try:
            arr = json.loads(out) if isinstance(out, str) else (out or [])
        except json.JSONDecodeError:
            continue
        if not arr:
            continue
        first = arr[0]
        args = {}
        for a in (first.get("args") or []):
            if isinstance(a, dict):
                args.update({str(k): v for k, v in a.items()})
        utt = ""
        for turn in reversed(item.get("dialogs") or []):
            if turn.get("role") == "user":
                utt = str(turn.get("content", "")).strip()
                break
        if not utt:
            continue
        rows.append({
            "id": str(item.get("id", i)),
            "utterance": utt,
            "gold_category": str(first.get("category", "")).strip(),
            "gold_args": args,
        })
    return rows


def strat_sample(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """
    按意图类别分层抽样：先保证每个类别至少 1 条（覆盖 247 类），
    剩下的按类别样本量比例分配，单类最多 4 条（避免"订酒店"这种大类吃满名额）。
    """
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["gold_category"]].append(r)
    for cat in by_cat:
        by_cat[cat].sort(key=lambda r: r["id"])
        rng.shuffle(by_cat[cat])

    cats = sorted(by_cat)
    if limit >= len(cats):
        quota = {c: 1 for c in cats}
        left = limit - len(cats)
        weights = {c: len(by_cat[c]) - 1 for c in cats}
        # 最大余数法按剩余样本量分配
        total_w = sum(weights.values()) or 1
        raw = {c: left * weights[c] / total_w for c in cats}
        base = {c: int(v) for c, v in raw.items()}
        rest = left - sum(base.values())
        for c in sorted(cats, key=lambda x: -(raw[x] - base[x]))[:max(0, rest)]:
            base[c] += 1
        for c in cats:
            quota[c] += min(base[c], max(0, len(by_cat[c]) - 1))
    else:
        quota = {c: 0 for c in cats}
        for c in cats[:limit]:
            quota[c] = 1

    picked = []
    for c in cats:
        picked.extend(by_cat[c][: min(quota[c], 4 if limit > len(cats) * 2 else 99, len(by_cat[c]))])
    if len(picked) > limit:
        rng.shuffle(picked)
        picked = picked[:limit]
    picked.sort(key=lambda r: r["gold_category"])
    return picked


# ----------------------------------------------------------------------------
# 2. 候选召回（端侧两段式的第一段）
# ----------------------------------------------------------------------------
def bigrams(s: str) -> set[str]:
    s = unicodedata.normalize("NFKC", s or "")
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def shortlist(utterance: str, schema: list[dict], topk: int) -> list[str]:
    """
    字符 n-gram 覆盖率打分（bigram 为主 + unigram 兜底）+ 全字命中加分。
    故意做得极轻：端侧可用、不过模型、微秒级。产出带 OTHER 兜底，保证"都不匹配"有出口。

    注意：不要用测试集本身去调同义词表，那等于在测集上过拟合召回器。
    """
    u_bg = bigrams(utterance)
    u_ch = set(unicodedata.normalize("NFKC", utterance or ""))
    scored = []
    for item in schema:
        cat = item["category"]
        if cat == OTHER:
            continue
        c_bg = bigrams(cat)
        if not c_bg:
            continue
        score = 0.7 * (len(u_bg & c_bg) / len(c_bg)) + 0.3 * (len(u_ch & set(cat)) / len(set(cat)))
        if all(ch in utterance for ch in cat):
            score += 0.5
        if cat in utterance:  # 类别名直接出现在话里，强信号
            score += 1.0
        if score > 0:
            scored.append((score, cat))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = [c for _, c in scored[:topk]]
    picked.append(OTHER)
    return picked


# ----------------------------------------------------------------------------
# 3. Prompt
# ----------------------------------------------------------------------------
# 提示词踩过的坑（别改回去）：
#  * 格式示例里写过 "候选里的类别名" 这种占位文字，0.5B 会把它当答案原样抄出来 → 必须给具体词。
#  * 没强调"候选里有近义的就别拒识"时，模型 62.5% 的样本直接倒向"其他意图" → 明确写死倾向。
SYS_HEAD = (
    "你是手机助手的意图解析器。读用户这一句话，从候选意图里选最接近的一个，并抽取参数。\n"
    "规则：\n"
    "1. 只输出一行 JSON，例如 {\"category\": \"关闭蓝牙\", \"args\": {}}。"
    "不要解释、不要代码块、不要多余文字。\n"
    "2. category 必须严格等于候选列表里的某一条类别名，一字不改，不许自己造词。\n"
    "3. 只要候选里有意思相近的，就选它。只有候选全部与用户所说无关时，才选\"其他意图\"。"
    "拿不准时也要选候选，不要拒识。\n"
    "4. args 只填该类别下列出的参数名，用户没提到的参数不要填；参数值原样摘取用户话里的说法，"
    "不换算、不编造。\n"
    "5. 没有参数就写 \"args\": {}。\n\n"
)


def build_messages(utterance: str, candidates: list[str], schema_map: dict) -> list[dict]:
    # 候选行不要写"（无参数）"这类尾部说明：0.5B 会把整行连注释一起抄成类别名。
    # 参数只作为提示信息跟在后面，归一化阶段还会再剥一次括号。
    lines = []
    for cat in candidates:
        args = schema_map.get(cat, [])
        lines.append(f"- {cat}" + (f"   [参数: {'、'.join(args)}]" if args else ""))
    system = SYS_HEAD + "候选意图：\n" + "\n".join(lines)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": utterance},
    ]


# ----------------------------------------------------------------------------
# 4. llama-server 进程与调用
# ----------------------------------------------------------------------------
class LlamaServer:
    def __init__(self, exe: str, gguf: str, port: int, ctx: int, threads: int, wait_sec: int = 120):
        self.exe, self.gguf, self.port = exe, gguf, port
        self.ctx, self.threads, self.wait_sec = ctx, threads, wait_sec
        self.proc = None
        self.log = tempfile.NamedTemporaryFile(delete=False, suffix=".log")

    def __enter__(self):
        for p in (self.exe, self.gguf):
            if not os.path.exists(p):
                raise SystemExit(f"[FATAL] 找不到 {p}")
        cmd = [self.exe, "-m", self.gguf, "-c", str(self.ctx), "-t", str(self.threads),
               "--host", "127.0.0.1", "--port", str(self.port), "-ngl", "0"]
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, creationflags=creation)
        deadline = time.time() + self.wait_sec
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit(f"[FATAL] llama-server 退出，日志：{self.log.name}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except Exception:
                time.sleep(0.5)
        raise SystemExit(f"[FATAL] llama-server {self.wait_sec}s 未就绪，日志：{self.log.name}")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def chat(self, messages: list[dict], max_tokens: int = 96) -> tuple[str, dict]:
        body = json.dumps({
            "messages": messages,
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": max_tokens,
            "stream": False,
            "cache_prompt": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=body, headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=180) as r:
            data = json.loads(r.read().decode("utf-8"))
        elapsed = (time.perf_counter() - t0) * 1000
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
        timings = data.get("timings") or {}
        timings["latency_ms"] = round(elapsed, 1)
        return content, timings


# ----------------------------------------------------------------------------
# 5. 输出解析与比对
# ----------------------------------------------------------------------------
def parse_prediction(text: str) -> tuple[str, dict]:
    """
    模型输出可能是纯 JSON、带 ```json 围栏、或前后夹解释。尽最大努力捞 JSON；
    再退一步用正则抓 "category" 和 "args"。
    """
    if not text:
        return "", {}
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()

    obj = None
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        start = t.find("{")
        while start >= 0 and obj is None:
            depth = 0
            for i in range(start, len(t)):
                if t[i] == "{":
                    depth += 1
                elif t[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(t[start:i + 1])
                        except json.JSONDecodeError:
                            pass
                        break
            start = t.find("{", start + 1)
    if isinstance(obj, list) and obj:
        obj = obj[0]

    cat, args = "", {}
    if isinstance(obj, dict):
        cat = str(obj.get("category") or obj.get("intent") or "").strip()
        raw_args = obj.get("args")
        if isinstance(raw_args, dict):
            args = {str(k): v for k, v in raw_args.items()}
        elif isinstance(raw_args, list):
            for a in raw_args:
                if isinstance(a, dict):
                    # 兼容数据集的 [{"始发站": "南京"}] 形态
                    for k, v in a.items():
                        if k not in ("name", "value"):
                            args[str(k)] = v
                        elif "name" in a and "value" in a:
                            args[str(a["name"])] = a["value"]
    if not cat:
        m = re.search(r'"?category"?\s*[:：]\s*"([^"]+)"', text)
        if m:
            cat = m.group(1).strip()
    return cat, args


def norm_value(v) -> str:
    s = unicodedata.normalize("NFKC", str(v if v is not None else "")).strip().lower()
    s = re.sub(r"\s+", "", s)
    s = s.strip("。.,，、\"'")
    return s


# 247 类里大量"同对象不同动词"的兄弟类（使能红外 / 设置红外 / 开启红外）。
# 严格准确率会把它们都算错，但对下游执行来说对象找对了才是关键，所以额外给一个诊断口径。
VERB_RE = re.compile(
    r"^(开启|打开|启用|使能|启动|关闭|关掉|停止|停用|禁用|退出|设置|修改|调整|调节|更改|"
    r"查询|查看|获取|取消|添加|删除|拨打|发送|播放|暂停|继续|切换|连接|断开|分享|上传|下载|"
    r"翻译|换算|计算|订|买|充|付|扫|拍|记|开|关)")


def split_verb(name: str) -> tuple[str, str]:
    m = VERB_RE.match(name or "")
    return (m.group(1), name[len(m.group(1)):]) if m else ("", name or "")


def canonicalize(cat: str, candidates: list[str]) -> str:
    """
    把模型吐出来的类别名对回候选表。这是输出归一化，不是给答案：只在形态差异上纠偏
    （抄了尾部括号说明、多打空格、把候选名嵌在长串里），语义错了照样算错。
    """
    if not cat:
        return ""
    raw = cat.strip().strip('"“”').strip()
    stripped = re.sub(r"[（(\[][^）)\]]*[）)\]]\s*$", "", raw).strip()
    if stripped in candidates:
        return stripped
    nospace = {c.replace(" ", ""): c for c in candidates}
    if stripped.replace(" ", "") in nospace:
        return nospace[stripped.replace(" ", "")]
    # 候选名被整段包含（如 "使能多任务（无参数）" / "就是使能多任务"）
    contained = [c for c in candidates if len(c) >= 3 and c in raw]
    if contained:
        return max(contained, key=len)
    # 最后用字符 bigram 相似度兜底，阈值卡高，避免把错答案"洗"成对的
    best, best_score = "", 0.0
    cb = bigrams(stripped)
    for c in candidates:
        xb = bigrams(c)
        if not xb or not cb:
            continue
        s = len(xb & cb) / max(len(xb), len(cb))
        if s > best_score:
            best, best_score = c, s
    return best if best_score >= 0.8 else stripped


# ----------------------------------------------------------------------------
# 6. 主流程
# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="端侧 GGUF 意图解析回归（XingChen-AGI 手机助手意图集）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--schema", default=DEFAULT_SCHEMA)
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--limit", type=int, default=400, help="抽样条数（按意图分层）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["shortlist", "full"], default="shortlist",
                    help="shortlist=端侧两段式（默认）；full=全量 247 类 schema（测上限）")
    ap.add_argument("--topk", type=int, default=12, help="候选意图个数（不含其他意图）")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--save-baseline", default=None)
    ap.add_argument("--max-acc-drop", type=float, default=0.02,
                    help="对比模式下允许的意图准确率绝对下降量")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    schema = load_schema(args.schema)
    schema_map = {s["category"]: s["args"] for s in schema}
    all_cats = [s["category"] for s in schema]
    rows = load_dataset(args.dataset)

    print("=" * 78)
    print("端侧 GGUF · 意图解析回归")
    print("=" * 78)
    print(f"数据集 : {os.path.abspath(args.dataset)}")
    print(f"         {len(rows)} 条 / {len({r['gold_category'] for r in rows})} 个意图 / {len(all_cats)} 类 schema")
    print(f"模型   : {os.path.abspath(args.gguf)}")
    print(f"模式   : {args.mode}" + (f"（top-{args.topk} 候选 + 其他意图）" if args.mode == "shortlist" else "（全量 247 类）"))

    samples = strat_sample(rows, args.limit, args.seed)
    print(f"抽样   : {len(samples)} 条，覆盖 {len({s['gold_category'] for s in samples})} 个意图，seed={args.seed}")

    # 6.1 召回阶段（不需要模型）：先算出天花板
    recall_hit = 0
    cand_map = {}
    for s in samples:
        cands = shortlist(s["utterance"], schema, args.topk) if args.mode == "shortlist" else all_cats
        cand_map[s["id"]] = cands
        if s["gold_category"] in cands:
            recall_hit += 1
    recall = recall_hit / len(samples) if samples else 0.0
    if args.mode == "shortlist":
        print(f"召回   : top-{args.topk} 覆盖正确意图 {recall_hit}/{len(samples)} = {recall * 100:.1f}%  "
              f"（这是准确率天花板）")
        curve = []
        for k in (1, 3, 5, 10, 15, 20, 30, 50):
            hit = sum(1 for s in samples
                      if s["gold_category"] in shortlist(s["utterance"], schema, k))
            curve.append(f"top-{k} {hit / len(samples) * 100:.0f}%")
        print("       召回曲线：" + " | ".join(curve))
    else:
        print(f"召回   : 全量 schema，天花板 100%")

    # 6.2 逐条推理
    results = []
    latencies = []
    with LlamaServer(args.server, args.gguf, args.port, ctx=4096, threads=args.threads) as srv:
        for i, s in enumerate(samples, 1):
            msgs = build_messages(s["utterance"], cand_map[s["id"]], schema_map)
            try:
                content, timings = srv.chat(msgs, max_tokens=args.max_tokens)
            except Exception as e:
                content, timings = "", {"error": str(e)}
            pred_cat_raw, pred_args = parse_prediction(content)
            pred_cat = canonicalize(pred_cat_raw, cand_map[s["id"]])
            results.append({
                "id": s["id"],
                "utterance": s["utterance"],
                "gold_category": s["gold_category"],
                "gold_args": s["gold_args"],
                "candidates": cand_map[s["id"]],
                "pred_raw": content.strip(),
                "pred_category_raw": pred_cat_raw,
                "pred_category": pred_cat,
                "pred_args": pred_args,
                "latency_ms": timings.get("latency_ms", 0),
            })
            if timings.get("latency_ms"):
                latencies.append(timings["latency_ms"])
            if not args.quiet and i % 25 == 0:
                acc = sum(1 for r in results if r["pred_category"] == r["gold_category"]) / len(results)
                print(f"  ... {i}/{len(samples)}  当前意图准确率 {acc * 100:.1f}%")

    # 6.3 指标
    n = len(results)
    intent_ok = sum(1 for r in results if r["pred_category"] == r["gold_category"])
    cond_total = sum(1 for r in results if r["gold_category"] in r["candidates"])
    cond_ok = sum(1 for r in results
                  if r["gold_category"] in r["candidates"] and r["pred_category"] == r["gold_category"])
    em = sum(1 for r in results
             if r["pred_category"] == r["gold_category"]
             and {k: norm_value(v) for k, v in r["pred_args"].items()}
             == {k: norm_value(v) for k, v in r["gold_args"].items()})

    # 诊断口径：剥掉动词后功能对象是否找对（严格准确率会把兄弟类全算错）
    object_ok = 0
    verb_only = 0
    for r in results:
        gv, go = split_verb(r["gold_category"])
        pv, po = split_verb(r["pred_category"])
        if go and go == po:
            object_ok += 1
            if gv != pv:
                verb_only += 1

    tp = fp = fn = 0
    name_right_value_wrong = 0
    for r in results:
        gold = {(k, norm_value(v)) for k, v in r["gold_args"].items()}
        pred = {(k, norm_value(v)) for k, v in r["pred_args"].items()}
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
        # 参数名对、值错
        gold_names = {k for k, _ in gold}
        for k, v in pred:
            if k in gold_names and (k, v) not in gold:
                name_right_value_wrong += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    gold_other = [r for r in results if r["gold_category"] == OTHER]
    reject_ok = sum(1 for r in gold_other if r["pred_category"] == OTHER)
    non_other = [r for r in results if r["gold_category"] != OTHER]
    false_reject = sum(1 for r in non_other if r["pred_category"] == OTHER)

    latencies.sort()
    p50 = latencies[len(latencies) // 2] if latencies else 0
    p90 = latencies[int(len(latencies) * 0.9)] if latencies else 0

    print()
    print("-" * 78)
    print(f"意图准确率     : {intent_ok / n * 100:.2f}%   ({intent_ok}/{n})")
    if args.mode == "shortlist":
        print(f"条件准确率     : {cond_ok / cond_total * 100:.2f}%   "
              f"(候选含正确答案的 {cond_total} 条里，模型选对 {cond_ok} 条)")
    print(f"完全正确(EM)   : {em / n * 100:.2f}%   (意图 + 全部参数都对)")
    print(f"功能对象一致   : {object_ok / n * 100:.2f}%   "
          f"(剥掉动词后对象对；其中仅动词选错 {verb_only} 条，严格判定里算错)")
    print(f"槽位 F1        : {f1 * 100:.2f}%   (P {prec * 100:.1f}% / R {rec * 100:.1f}%，"
          f"TP {tp} / FP {fp} / FN {fn})")
    print(f"参数名对值错   : {name_right_value_wrong} 次")
    print(f"拒识           : 该拒识 {len(gold_other)} 条，拒对 {reject_ok} 条"
          f"（{reject_ok / max(1, len(gold_other)) * 100:.1f}%）；"
          f"不该拒识却拒了 {false_reject} 条（{false_reject / max(1, len(non_other)) * 100:.1f}%）")
    print(f"单条延迟       : P50 {p50:.0f}ms / P90 {p90:.0f}ms")

    # 6.4 典型失败
    fails = [r for r in results if r["pred_category"] != r["gold_category"]]
    print(f"\n[意图判错 {len(fails)} 条，前 12 条]")
    for r in fails[:12]:
        in_cand = "候选命中" if r["gold_category"] in r["candidates"] else "候选未召回"
        print(f"  {r['utterance']}")
        print(f"    期望 {r['gold_category']}  |  预测 {r['pred_category'] or '(空)'}  [{in_cand}]")

    # 6.5 落盘
    result = {
        "schema": "intent-golden-baseline/1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "engine": {
            "gguf": os.path.abspath(args.gguf),
            "mode": args.mode,
            "topk": args.topk if args.mode == "shortlist" else None,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
        },
        "metrics": {
            "n": n,
            "intent_acc": round(intent_ok / n, 6),
            "shortlist_recall": round(recall, 6),
            "cond_acc": round(cond_ok / cond_total, 6) if cond_total else None,
            "em": round(em / n, 6),
            "object_match": round(object_ok / n, 6),
            "verb_only_wrong": verb_only,
            "arg_precision": round(prec, 6),
            "arg_recall": round(rec, 6),
            "arg_f1": round(f1, 6),
            "name_right_value_wrong": name_right_value_wrong,
            "reject_recall": round(reject_ok / len(gold_other), 6) if gold_other else None,
            "false_reject_rate": round(false_reject / len(non_other), 6) if non_other else None,
            "latency_p50_ms": p50,
            "latency_p90_ms": p90,
        },
        "samples": results,
    }

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = os.path.join(args.out_dir, f"intent_gguf_{stamp}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n[输出] {path}")

    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)) or ".", exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[基线] 已冻结 → {os.path.abspath(args.save_baseline)}")

    if args.baseline:
        return compare(result, args.baseline, args.max_acc_drop)
    return 0


def compare(cur: dict, baseline_path: str, max_drop: float) -> int:
    with open(baseline_path, encoding="utf-8") as f:
        base = json.load(f)
    bc = base["metrics"]
    cc = cur["metrics"]
    print()
    print("=" * 78)
    print("基线对比")
    print("=" * 78)
    print(f"意图准确率 : {bc['intent_acc'] * 100:.2f}% → {cc['intent_acc'] * 100:.2f}%  "
          f"({(cc['intent_acc'] - bc['intent_acc']) * 100:+.2f}pp)")
    print(f"槽位 F1    : {bc['arg_f1'] * 100:.2f}% → {cc['arg_f1'] * 100:.2f}%  "
          f"({(cc['arg_f1'] - bc['arg_f1']) * 100:+.2f}pp)")
    print(f"EM         : {bc['em'] * 100:.2f}% → {cc['em'] * 100:.2f}%")

    old = {s["id"]: s for s in base.get("samples", [])}
    new_bad = [s for s in cur["samples"]
               if s["id"] in old
               and old[s["id"]]["gold_category"] == old[s["id"]]["pred_category"]
               and s["gold_category"] != s["pred_category"]]
    fixed = [s for s in cur["samples"]
             if s["id"] in old
             and old[s["id"]]["gold_category"] != old[s["id"]]["pred_category"]
             and s["gold_category"] == s["pred_category"]]
    print(f"\n新错 {len(new_bad)} 条 / 修好 {len(fixed)} 条")
    for s in new_bad[:8]:
        print(f"  [新错] {s['utterance']}  期望 {s['gold_category']} → 预测 {s['pred_category']}")

    drop = bc["intent_acc"] - cc["intent_acc"]
    if drop > max_drop:
        print(f"\n[FAIL] 意图准确率下降 {drop * 100:.2f}pp，超过阈值 {max_drop * 100:.2f}pp")
        return 1
    print(f"\n[PASS] 意图准确率变化 {(cc['intent_acc'] - bc['intent_acc']) * 100:+.2f}pp，在阈值内")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
