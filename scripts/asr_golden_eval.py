# -*- coding: utf-8 -*-
"""
asr_golden_eval.py —— 黄金集 ASR 回归评估器（CER / 句子准确率 / 分组拆解 / 基线对比）
================================================================================

干什么
------
拿 golden_asr_v1.jsonl（500 条冻结样本），逐条解码，算 CER，并按说话人 / 句长 / 边界词 /
时长分组拆解，最后和一份 baseline JSON 对比，CER 倒退超过阈值就以非 0 退出码告警。
适合放进 CI 或提交前自检。

为什么要单独写这个脚本（而不是直接跑 App）
----------------------------------------
App 里的 SherpaAsrEngine 是**流式**引擎：麦克风喂数据 + VAD + 端点检测 + 去重 + 打断状态机。
拿它跑离线 wav，端点规则（2.4s 尾静音）会让短句迟迟不 final，也不方便"一条 wav 对一条文本"对齐。
本脚本用 **同一个模型 + 同一套解码参数**（transducer / greedy_search / max_active_paths=4 /
threads=2 / 80 维 fbank / 16k），但每条 wav 独立开一个 stream，末尾 input_finished() 收尾，
做到一条音频 = 一条转写，CER 才可解释、可对比。

它测的是「声学模型 + 解码配置」的回归；VAD / 端点 / 状态机那部分由
scripts/run_voice_regression.ps1 在真机上覆盖。两层互补，别互相替代。

依赖
----
  * Python 3.9+
  * numpy
  * sherpa-onnx（Python 包）。本仓库已有一份：.local/benchmarks/nova14-gpu/asr-ctc-ab/python-deps
    脚本会自动找；也可以用 --python-deps 指定，或直接 pip install sherpa-onnx

用法
----
  # 首次：冻结基线
  py scripts/asr_golden_eval.py --golden testdata/golden/golden_asr_v1.jsonl \
      --model-dir models/asr --save-baseline testdata/golden/asr_baseline_v1.json

  # 日常：和基线对比，CER 上涨超过 1%（绝对值）就失败
  py scripts/asr_golden_eval.py --golden testdata/golden/golden_asr_v1.jsonl \
      --baseline testdata/golden/asr_baseline_v1.json --max-cer-delta 0.01

  # 冒烟：只跑 30 条
  py scripts/asr_golden_eval.py --limit 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
import unicodedata
import wave
from datetime import datetime, timezone
from difflib import SequenceMatcher

# ----------------------------------------------------------------------------
# 路径默认值（相对仓库根目录解析，脚本放在 scripts/ 下）
# ----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_GOLDEN = os.path.join(REPO_ROOT, "testdata", "golden", "golden_asr_v1.jsonl")
# 默认评估"真机实际打包的那套模型"（rawfile 会进 HAP），而不是仓库根目录的 models/asr。
# 两者不是同一套模型：rawfile 是中文流式 14M 系列，models/asr 是 bilingual-zh-en-2023-02-20。
# 回归要看用户真正听到的东西，所以基线对准 rawfile。
DEFAULT_MODEL_DIR = os.path.join(REPO_ROOT, "entry", "src", "main", "resources", "rawfile", "models", "asr")
# 仓库里已有的 sherpa-onnx Python 兜底目录（按需改）
DEFAULT_PY_DEPS_CANDIDATES = [
    os.path.join(REPO_ROOT, ".local", "benchmarks", "nova14-gpu", "asr-ctc-ab", "python-deps"),
]

MODEL_FILES = {
    "encoder": "encoder-epoch-99-avg-1.int8.onnx",
    "joiner": "joiner-epoch-99-avg-1.onnx",
    "tokens": "tokens.txt",
}
# decoder 单独处理：fp32 优先。实测（500 条黄金集）int8 decoder 会把 CER 从 2.7% 抬到 33%，
# 因为 decoder 里是 embedding 查表 + 线性层，int8 量化直接破坏词嵌入，输出会反复吐同一个字。
DECODER_FP32 = "decoder-epoch-99-avg-1.onnx"
DECODER_INT8 = "decoder-epoch-99-avg-1.int8.onnx"

# 解码参数：与 src/core/SherpaAsrEngine.cpp Init() 保持一致
DECODE_CFG = {
    "num_threads": 2,
    "sample_rate": 16000,
    "feature_dim": 80,
    "decoding_method": "greedy_search",
    "max_active_paths": 4,
}


# ----------------------------------------------------------------------------
# 0. 环境准备
# ----------------------------------------------------------------------------
def ensure_sherpa(python_deps: str | None) -> None:
    """确保能 import sherpa_onnx。找不到就按候选目录补 sys.path，最后给出明确报错。"""
    try:
        import sherpa_onnx  # noqa: F401
        return
    except ImportError:
        pass

    candidates = []
    if python_deps:
        candidates.append(python_deps)
    env_path = os.environ.get("SHERPA_PY_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.extend(DEFAULT_PY_DEPS_CANDIDATES)

    for cand in candidates:
        if cand and os.path.isdir(os.path.join(cand, "sherpa_onnx")):
            sys.path.insert(0, cand)
            try:
                import sherpa_onnx  # noqa: F401
                print(f"[env] sherpa_onnx 来自 {cand}")
                return
            except ImportError as e:
                sys.path.pop(0)
                print(f"[env] {cand} 里找到 sherpa_onnx 但导入失败：{e}", file=sys.stderr)

    print(
        "[FATAL] 找不到 sherpa_onnx。\n"
        "  方案一：pip install sherpa-onnx numpy\n"
        "  方案二：--python-deps <含 sherpa_onnx 目录的路径>\n"
        "  方案三：设置环境变量 SHERPA_PY_PATH",
        file=sys.stderr,
    )
    raise SystemExit(2)


# sherpa 特殊标记：<sil> 静音令牌在 C API 输出里被渲染成大写 SIL，<unk>/<blk> 也一并处理。
# 大写 SIL 在中文输出里不可能是正常内容，直接全文剔除是安全的。
RE_SPECIAL = re.compile(r"<sil>|<unk>|<blk>|SIL")


# ----------------------------------------------------------------------------
# 1. 文本归一化与 CER
# ----------------------------------------------------------------------------
def normalize(text: str) -> str:
    """
    CER 前的归一化：剔掉 sherpa 的特殊标记 -> 全半角统一 -> 去掉空白与所有标点 -> 英文小写。
    不删数字、不删字母：这些是内容，删了等于作弊。

    关于 "SIL"：模型偶尔会把静音令牌（<sil>）当普通词吐出来（本集 500 条里有 4 条），
    sherpa 的 C API 把它渲染成大写 SIL。它不是识别内容，先剔掉再算 CER；
    但它同时是 UI 层的显示缺陷，主流程会单独计数并告警。
    """
    text = RE_SPECIAL.sub("", text or "")
    text = unicodedata.normalize("NFKC", text)
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("Z") or cat.startswith("C"):  # 空白/控制符
            continue
        if cat.startswith("P"):  # 标点
            continue
        out.append(ch.lower())
    return "".join(out)


def edit_distance_ops(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """
    字符级编辑距离，返回 (替换数S, 删除数D, 插入数I, 参考长度N)。
    D = 漏识（ref 有、hyp 没有），I = 幻觉（hyp 多出来的）。
    用两行滚动 DP，O(len(ref)*len(hyp))，中文句长几十字，够快。
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m, 0
    # dp 存 (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
            else:
                sub = prev[j - 1]
                dele = prev[j]
                ins = cur[j - 1]
                # 优先替换（同样的代价下更直观），再删除，再插入
                best = min(sub[0] + 1, dele[0] + 1, ins[0] + 1)
                if sub[0] + 1 == best:
                    cur.append((best, sub[1] + 1, sub[2], sub[3]))
                elif dele[0] + 1 == best:
                    cur.append((best, dele[1], dele[2] + 1, dele[3]))
                else:
                    cur.append((best, ins[1], ins[2], ins[3] + 1))
        prev = cur
    cost, s, d, i_ = prev[m]
    return s, d, i_, n


def format_diff(ref: str, hyp: str, max_len: int = 120) -> str:
    """把 ref/hyp 的差异标出来：[-删-] {+插+} [~换~]，方便肉眼定位错误。"""
    sm = SequenceMatcher(None, ref, hyp, autojunk=False)
    parts = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            parts.append(ref[i1:i2])
        elif tag == "delete":
            parts.append("[-" + ref[i1:i2] + "-]")
        elif tag == "insert":
            parts.append("{+" + hyp[j1:j2] + "+}")
        else:
            parts.append("[-" + ref[i1:i2] + "-]{+" + hyp[j1:j2] + "+}")
    out = "".join(parts)
    return out[:max_len] + ("…" if len(out) > max_len else "")


# ----------------------------------------------------------------------------
# 2. 模型与解码
# ----------------------------------------------------------------------------
def resolve_decoder(model_dir: str, explicit: str | None) -> tuple[str, bool]:
    """
    选 decoder：显式指定 > model_dir 里的 fp32 > model_dir 里的 int8。
    返回 (路径, 是否 int8)。int8 会打印醒目告警——它会让 CER 劣化一个数量级。
    """
    if explicit:
        p = os.path.abspath(explicit)
        if not os.path.exists(p):
            raise SystemExit(f"[FATAL] 指定的 decoder 不存在：{p}")
        return p, "int8" in os.path.basename(p).lower()

    fp32 = os.path.join(model_dir, DECODER_FP32)
    if os.path.exists(fp32):
        return fp32, False
    int8 = os.path.join(model_dir, DECODER_INT8)
    if os.path.exists(int8):
        return int8, True
    raise SystemExit(f"[FATAL] {model_dir} 里没有 {DECODER_FP32} 或 {DECODER_INT8}")


def build_recognizer(model_dir: str, decoder_path: str):
    """按 SherpaAsrEngine 的配置建一个流式 transducer 识别器（关闭端点，由 input_finished 收尾）。"""
    import sherpa_onnx

    missing = [f for f in MODEL_FILES.values() if not os.path.exists(os.path.join(model_dir, f))]
    if missing:
        raise SystemExit(f"[FATAL] {model_dir} 缺少模型文件: {missing}")

    paths = {k: os.path.join(model_dir, v) for k, v in MODEL_FILES.items()}
    kwargs = dict(
        tokens=paths["tokens"],
        encoder=paths["encoder"],
        decoder=decoder_path,
        joiner=paths["joiner"],
        decoding_method=DECODE_CFG["decoding_method"],
        max_active_paths=DECODE_CFG["max_active_paths"],
        num_threads=DECODE_CFG["num_threads"],
        sample_rate=DECODE_CFG["sample_rate"],
        feature_dim=DECODE_CFG["feature_dim"],
        enable_endpoint_detection=False,
    )
    try:
        return sherpa_onnx.OnlineRecognizer.from_transducer(provider="cpu", **kwargs)
    except TypeError:
        # 老版本没有 provider 参数
        return sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)


def read_wav_16k_mono(path: str):
    """读 wav -> float32 [-1,1]。只接受 16k/单声道/16bit（AISHELL-1 规范），其它抛错。"""
    import numpy as np

    with wave.open(path, "rb") as w:
        ch, width, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        if ch != 1 or width != 2 or sr != 16000:
            raise ValueError(f"格式不符: channels={ch} width={width} sr={sr}（要求 1/2/16000）")
        raw = w.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def decode_one(rec, path: str) -> tuple[str, float, float]:
    """解码一个 wav，返回 (hyp, 音频秒数, 解码毫秒)。"""
    pcm, sr = read_wav_16k_mono(path)
    t0 = time.perf_counter()
    stream = rec.create_stream()
    stream.accept_waveform(sr, pcm)
    stream.input_finished()
    while rec.is_ready(stream):
        rec.decode_stream(stream)
    hyp = rec.get_result(stream).strip()
    decode_ms = (time.perf_counter() - t0) * 1000.0
    return hyp, len(pcm) / float(sr), decode_ms


# ----------------------------------------------------------------------------
# 3. 指标聚合
# ----------------------------------------------------------------------------
def duration_bucket(sec: float) -> str:
    if sec < 3.0:
        return "<3s"
    if sec < 5.0:
        return "3-5s"
    return ">=5s"


def new_agg() -> dict:
    return {"n": 0, "cer_num": 0, "cer_den": 0, "sent_ok": 0}


def push(agg: dict, s: int, d: int, i_: int, n: int, ok: bool) -> None:
    agg["n"] += 1
    agg["cer_num"] += s + d + i_
    agg["cer_den"] += n
    agg["sent_ok"] += 1 if ok else 0


def finalize(agg: dict) -> dict:
    return {
        "n": agg["n"],
        "cer": round(agg["cer_num"] / agg["cer_den"], 6) if agg["cer_den"] else 0.0,
        "sent_acc": round(agg["sent_ok"] / agg["n"], 6) if agg["n"] else 0.0,
    }


# ----------------------------------------------------------------------------
# 4. 主流程
# ----------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="黄金集 ASR 回归评估（CER + 分组 + 基线对比）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--golden", default=DEFAULT_GOLDEN, help="golden_asr_v1.jsonl")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="ASR 模型目录")
    ap.add_argument("--decoder", default=None,
                    help="单独指定 decoder onnx（默认优先用 model-dir 里的 fp32，回退 int8）")
    ap.add_argument("--python-deps", default=None, help="sherpa_onnx 所在目录（可选）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用，0=全跑）")
    ap.add_argument("--baseline", default=None, help="基线 JSON；给定时进入对比模式")
    ap.add_argument("--save-baseline", default=None, help="把本次结果写成基线 JSON")
    ap.add_argument("--max-cer-delta", type=float, default=0.01,
                    help="对比模式下允许的 CER 绝对上升量，超过则退出码 1")
    ap.add_argument("--out-dir", default=None, help="报告输出目录（默认不落盘，只打印）")
    ap.add_argument("--top-errors", type=int, default=15, help="打印错误最多的前 N 条")
    ap.add_argument("--quiet", action="store_true", help="只打印总结，不打每句进度")
    args = ap.parse_args()

    ensure_sherpa(args.python_deps)
    import numpy  # noqa: F401  确认 numpy 在

    if not os.path.exists(args.golden):
        print(f"[FATAL] 找不到黄金集：{args.golden}", file=sys.stderr)
        return 2

    # 4.1 读黄金集（行级流式读取，500 条无所谓大小，但保持和生成端一致的写法）
    rows = []
    with open(args.golden, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    golden_sha = hashlib.sha256(open(args.golden, "rb").read()).hexdigest()

    print("=" * 78)
    print("ASR 黄金集回归评估")
    print("=" * 78)
    print(f"黄金集   : {os.path.abspath(args.golden)}")
    print(f"           {len(rows)} 条  sha256={golden_sha[:16]}…")
    print(f"模型目录 : {os.path.abspath(args.model_dir)}")
    decoder_path, decoder_is_int8 = resolve_decoder(args.model_dir, args.decoder)
    print(f"decoder  : {os.path.basename(decoder_path)}"
          + ("   <-- int8" if decoder_is_int8 else ""))
    if decoder_is_int8:
        fp32_sibling = os.path.join(args.model_dir, DECODER_FP32)
        print()
        if os.path.exists(fp32_sibling):
            print("  [WARN] 目录里同时存在 fp32 decoder 却用了 int8。int8 量化会破坏 token embedding，")
            print("         bilingual-zh-en-2023-02-20 这套实测 CER 从 4.5% 劣化到 35.8%。请优先 fp32。")
        else:
            print("  [note] 该目录只有 int8 decoder。int8 是否可用取决于模型自身的量化质量：")
            print("         真机这套（rawfile，中文流式 14M）实测 CER 4.42%，正常；")
            print("         bilingual-zh-en-2023-02-20 的 int8 decoder 实测 35.83%，不可用。")
    print(f"解码配置 : {DECODE_CFG['decoding_method']} / max_active_paths={DECODE_CFG['max_active_paths']}"
          f" / threads={DECODE_CFG['num_threads']} / fbank{DECODE_CFG['feature_dim']}")

    rec = build_recognizer(args.model_dir, decoder_path)

    # 4.2 预热一次（首条要把 ORT session 跑热，不然第一条耗时虚高）
    try:
        decode_one(rec, rows[0]["audio_path"])
    except Exception as e:
        print(f"[WARN] 预热失败：{e}", file=sys.stderr)

    # 4.3 逐条解码
    overall = new_agg()
    groups = {"speaker": {}, "length_bin": {}, "boundary": {}, "tag": {}, "duration": {}}
    details, failed_files = [], []
    sil_hits = 0
    t_start = time.perf_counter()

    for idx, r in enumerate(rows, 1):
        path = r["audio_path"]
        if not os.path.exists(path):
            failed_files.append(path)
            continue
        try:
            hyp, audio_sec, decode_ms = decode_one(rec, path)
        except Exception as e:
            failed_files.append(f"{path} ({e})")
            continue

        ref = normalize(r["text"])
        hyp_n = normalize(hyp)
        if "SIL" in hyp or "<sil>" in hyp.lower():
            sil_hits += 1
        s, d, i_, n = edit_distance_ops(ref, hyp_n)
        ok = (hyp_n == ref)

        push(overall, s, d, i_, n, ok)
        # 分组：一条样本可能同时进多个组，CER 在每个组内独立累计
        push(groups["speaker"].setdefault(r.get("speaker_id", "UNKNOWN"), new_agg()), s, d, i_, n, ok)
        push(groups["length_bin"].setdefault(r.get("length_bin", "unknown"), new_agg()), s, d, i_, n, ok)
        push(groups["boundary"].setdefault("含边界词" if r.get("is_boundary") else "普通句", new_agg()), s, d, i_, n, ok)
        for tag in (r.get("tags") or ["none"]):
            push(groups["tag"].setdefault(tag, new_agg()), s, d, i_, n, ok)
        push(groups["duration"].setdefault(duration_bucket(audio_sec), new_agg()), s, d, i_, n, ok)

        details.append({
            "audio_path": path,
            "speaker_id": r.get("speaker_id"),
            "length_bin": r.get("length_bin"),
            "is_boundary": bool(r.get("is_boundary")),
            "tags": r.get("tags") or [],
            "ref": r["text"],
            "hyp": hyp,
            "S": s, "D": d, "I": i_, "N": n,
            "errors": s + d + i_,
            "audio_sec": round(audio_sec, 3),
            "decode_ms": round(decode_ms, 1),
            "rtf": round(decode_ms / 1000.0 / audio_sec, 4) if audio_sec else 0.0,
        })

        if not args.quiet and idx % 50 == 0:
            print(f"  ... {idx}/{len(rows)} 累计CER={overall['cer_num'] / max(1, overall['cer_den']):.4f}")

    total_sec = time.perf_counter() - t_start
    if not details:
        print("[FATAL] 没有一条成功解码，检查模型和音频路径。", file=sys.stderr)
        return 2

    # 4.4 汇总
    agg = finalize(overall)
    lat = sorted(d["decode_ms"] for d in details)
    audio_total = sum(d["audio_sec"] for d in details)
    decode_total = sum(d["decode_ms"] for d in details) / 1000.0

    print()
    print("-" * 78)
    print(f"CER            : {agg['cer'] * 100:.2f}%   "
          f"(替换 {sum(d['S'] for d in details)} / 删除 {sum(d['D'] for d in details)} / "
          f"插入 {sum(d['I'] for d in details)}，参考字数 {overall['cer_den']})")
    print(f"句子完全正确率 : {agg['sent_acc'] * 100:.2f}%   ({overall['sent_ok']}/{agg['n']})")
    print(f"音频总时长     : {audio_total:.1f}s   解码总耗时 {decode_total:.1f}s   "
          f"整体 RTF {decode_total / audio_total:.4f}")
    print(f"单句延迟       : P50 {statistics.median(lat):.0f}ms / "
          f"P90 {lat[int(len(lat) * 0.9)]:.0f}ms / Max {lat[-1]:.0f}ms")
    if failed_files:
        print(f"[WARN] 跳过 {len(failed_files)} 条（文件缺失或格式不符），例如：{failed_files[:3]}")
    if sil_hits:
        print(f"[WARN] {sil_hits} 条输出里混入了 SIL 静音标记（CER 已剔除，但 UI 会把它当文字显示，"
              f"建议在 OnResult 回调里过滤 <sil> 令牌）")

    # 4.5 分组表
    def print_group(name: str, title: str) -> None:
        print()
        print(f"[{title}]")
        for key, a in sorted(groups[name].items(), key=lambda kv: -finalize(kv[1])["n"]):
            f = finalize(a)
            print(f"  {str(key):<12} n={f['n']:<4} CER={f['cer'] * 100:6.2f}%   句准={f['sent_acc'] * 100:6.2f}%")

    print_group("speaker", "按说话人")
    print_group("length_bin", "按句长档")
    print_group("boundary", "按边界样本")
    print_group("tag", "按易错词标签（可重叠）")
    print_group("duration", "按时长")

    # 4.6 最差样本
    worst = sorted(details, key=lambda d: (-d["errors"], d["audio_sec"]))[: args.top_errors]
    print()
    print(f"[错误最多的 {len(worst)} 条]")
    for d in worst:
        if d["errors"] == 0:
            continue
        print(f"  [{d['speaker_id']}] 错 {d['errors']} 字 ({d['audio_sec']:.2f}s)")
        print(f"    ref: {d['ref']}")
        print(f"    hyp: {d['hyp']}")
        print(f"    diff: {format_diff(normalize(d['ref']), normalize(d['hyp']))}")

    # 4.7 组装结果 JSON
    result = {
        "schema": "asr-golden-baseline/1",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "golden": {"path": os.path.abspath(args.golden), "count": len(rows), "sha256": golden_sha},
        "engine": {
            "model_dir": os.path.abspath(args.model_dir),
            "decoder": os.path.basename(decoder_path),
            "decoder_int8": decoder_is_int8,
            "decode": DECODE_CFG,
            "sherpa_onnx": _sherpa_version(),
            "endpoint_detection": False,
        },
        "metrics": {
            "cer": agg["cer"],
            "sentence_acc": agg["sent_acc"],
            "n_utts": agg["n"],
            "ref_chars": overall["cer_den"],
            "sub": sum(d["S"] for d in details),
            "del": sum(d["D"] for d in details),
            "ins": sum(d["I"] for d in details),
            "audio_sec": round(audio_total, 2),
            "decode_sec": round(decode_total, 2),
            "rtf": round(decode_total / audio_total, 4),
            "sil_leak_utts": sil_hits,
            "latency_ms_p50": round(statistics.median(lat), 1),
            "latency_ms_p90": round(lat[int(len(lat) * 0.9)], 1),
            "latency_ms_max": round(lat[-1], 1),
        },
        "groups": {k: {kk: finalize(vv) for kk, vv in v.items()} for k, v in groups.items()},
        "utterances": details,
    }

    # 4.8 落盘
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_json = os.path.join(args.out_dir, f"asr_golden_{stamp}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print()
        print(f"[输出] {out_json}")

    if args.save_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_baseline)) or ".", exist_ok=True)
        with open(args.save_baseline, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"[基线] 已冻结 → {os.path.abspath(args.save_baseline)}")

    # 4.9 基线对比（回归闸门）
    if args.baseline:
        if not os.path.exists(args.baseline):
            print(f"[FATAL] 找不到基线：{args.baseline}", file=sys.stderr)
            return 2
        return compare_with_baseline(result, args.baseline, args.max_cer_delta)

    return 0


def _sherpa_version() -> str:
    try:
        import sherpa_onnx
        return getattr(sherpa_onnx, "__version__", "unknown")
    except Exception:
        return "unknown"


def compare_with_baseline(cur: dict, baseline_path: str, max_delta: float) -> int:
    """和基线比：总体 CER / 分组 CER / 逐句新增错误。返回退出码。"""
    with open(baseline_path, encoding="utf-8") as f:
        base = json.load(f)

    bc = base["metrics"]["cer"]
    cc = cur["metrics"]["cer"]
    delta = cc - bc

    print()
    print("=" * 78)
    print("基线对比")
    print("=" * 78)
    print(f"基线   : {os.path.abspath(baseline_path)}  ({base['created_at']})")
    print(f"基线CER: {bc * 100:.2f}%    当前CER: {cc * 100:.2f}%    Δ={delta * 100:+.2f}pp")
    print(f"句子准 : {base['metrics']['sentence_acc'] * 100:.2f}% → "
          f"{cur['metrics']['sentence_acc'] * 100:.2f}%   "
          f"Δ={(cur['metrics']['sentence_acc'] - base['metrics']['sentence_acc']) * 100:+.2f}pp")
    print(f"RTF    : {base['metrics']['rtf']:.4f} → {cur['metrics']['rtf']:.4f}")

    # 分组退化
    worse = []
    for group, items in cur["groups"].items():
        for key, v in items.items():
            b = base.get("groups", {}).get(group, {}).get(key)
            if not b or b["n"] != v["n"]:
                continue
            d = v["cer"] - b["cer"]
            if d > 0.001:
                worse.append((group, key, b["cer"], v["cer"], d))
    if worse:
        print("\n分组退化（CER 上升 > 0.1pp）：")
        for group, key, b, c, d in sorted(worse, key=lambda x: -x[4])[:10]:
            print(f"  {group}/{key}: {b * 100:.2f}% → {c * 100:.2f}%  ({d * 100:+.2f}pp)")

    # 逐句定位：新出错 / 修好了
    base_map = {u["audio_path"]: u for u in base.get("utterances", [])}
    new_bad, fixed = [], []
    for u in cur["utterances"]:
        b = base_map.get(u["audio_path"])
        if not b:
            continue
        was_ok, is_ok = b["errors"] == 0, u["errors"] == 0
        if was_ok and not is_ok:
            new_bad.append(u)
        elif not was_ok and is_ok:
            fixed.append(u)
    print(f"\n新出错 {len(new_bad)} 条 / 修好 {len(fixed)} 条")
    for u in new_bad[:10]:
        print(f"  [新错] {u['ref']}")
        print(f"         → {u['hyp']}")

    ok = delta <= max_delta
    print()
    if ok:
        print(f"[PASS] CER 上升 {delta * 100:+.2f}pp，未超过阈值 {max_delta * 100:.2f}pp")
        return 0
    print(f"[FAIL] CER 上升 {delta * 100:+.2f}pp，超过阈值 {max_delta * 100:.2f}pp —— 视为回归")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
