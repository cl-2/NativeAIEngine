"""Run the fixed ASR and intent datasets in the signed HarmonyOS app over HDC."""

import argparse
from datetime import datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path, PureWindowsPath
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import wave

sys.dont_write_bytecode = True
import asr_golden_eval as asr
import intent_gguf_eval as intent


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = "com.example.ohosnativeaiengine"
FILES = "data/storage/el2/base/haps/entry/files"
WORK = FILES + "/device-eval"
OUTPUT = ROOT / "performance/device-eval"
FROZEN = OUTPUT / "baseline.json"
DEFAULT_HAP = ROOT / "entry/build/default/outputs/default/entry-default-signed.hap"
MNN_ASSETS = ROOT / ".local/benchmarks/mnn"
CTC_ASSETS = ROOT / ".local/benchmarks/nova14-gpu/asr-ctc-ab"
PARAFORMER_ASSETS = ROOT / ".local/models/paraformer"
EXTRACTIVE_ASSETS = ROOT / ".local/models/intent-extractive"


def model_assets(args, jobs):
    assets = {}
    if "asr" in jobs and args.asr_model in ("paraformer", "paraformer-preopt"):
        assets["asr/paraformer"] = [PARAFORMER_ASSETS / name for name in ("model.int8.onnx", "tokens.txt")]
    if "asr" in jobs and args.asr_model in ("ort", "onnx"):
        assets["asr/small-ctc"] = [CTC_ASSETS / name for name in
                                  ("model.int8.onnx", "model.optimized.ort", "tokens.txt")]
    if "intent" in jobs and args.llm == "mnn":
        assets["llm/mnn-eval"] = [MNN_ASSETS / "fixed-config.json"] + [
            MNN_ASSETS / "qwen25-05b" / name for name in
            ("llm_config.json", "llm.mnn", "llm.mnn.weight", "tokenizer.mtok", "embeddings_bf16.bin")]
    if "intent" in jobs and args.llm == "extractive":
        assets["intent/extractive"] = [EXTRACTIVE_ASSETS / name for name in ("model.json", "weights.f32")]
        if any(not path.is_file() for path in assets["intent/extractive"]):
            raise ValueError("缺少专用意图模型，请先运行 python scripts/export_extractive_intent.py")
    for paths in assets.values():
        for path in paths:
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"缺少优化模型文件 {path}")
    return assets


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def audio_key(path):
    return PureWindowsPath(path.replace("/", "\\")).name


def load_inputs(args):
    jobs, references, hashes = {}, {}, {}
    if args.suite in ("all", "asr"):
        folder = ROOT / "testdata/golden"
        rows = [json.loads(line) for line in (folder / "golden_asr_v1.jsonl").read_text("utf-8-sig").splitlines()
                if line.strip()]
        references["asr"] = {audio_key(row["audio_path"]): row for row in read_json(folder / "asr_baseline_v1.json")["utterances"]}
        audio_index = {path.name: path for path in args.audio_root.rglob("*.wav")} if args.audio_root else {}
        files, inputs = {}, []
        for row in rows[:args.limit or len(rows)]:
            key = audio_key(row["audio_path"])
            path = audio_index.get(key) if args.audio_root else Path(row["audio_path"])
            if key in files or path is None or not path.is_file():
                raise ValueError(f"ASR 音频缺失或文件名重复 {key}，可用 --audio-root 指定 WAV 根目录")
            with wave.open(str(path)) as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                    raise ValueError(f"{path} 必须是 16 kHz 单声道 PCM16")
            if references["asr"][key]["ref"] != row["text"]:
                raise ValueError(f"ASR 基线文本不匹配 {key}")
            files[key] = path
            inputs.append((key, row["text"], sha256(path.read_bytes()).hexdigest()))
        jobs["asr"] = files
        hashes["asr"] = fingerprint(inputs)
    if args.suite in ("all", "intent"):
        folder = ROOT / "testdata/xingchen"
        baseline = read_json(folder / "intent_baseline_v1.json")
        references["intent"] = {row["id"]: row for row in baseline["samples"]}
        dataset = {row["id"]: row for row in intent.load_dataset(str(folder / "intent_recognition_intelligent_phone_dataset.json"))}
        schema = {row["category"]: row["args"] for row in intent.load_schema(str(folder / "intent_schema_phone.json"))}
        prompts = []
        for row in baseline["samples"][:args.limit or len(baseline["samples"])]:
            actual = dataset[row["id"]]
            if any(actual[key] != row[key] for key in ("utterance", "gold_category", "gold_args")):
                raise ValueError(f"意图基线样本与数据集不一致 {row['id']}")
            messages = intent.build_messages(row["utterance"], row["candidates"], schema)
            prompts.append({"id": row["id"], "prompt": messages[-1]["content"],
                            "history": json.dumps(messages[:-1], ensure_ascii=False)})
        if len({row["id"] for row in prompts}) != len(prompts):
            raise ValueError("意图样本 ID 重复")
        jobs["intent"] = prompts
        hashes["intent"] = fingerprint(prompts)
        # Preserve the existing frozen baseline fingerprint.
        if args.llm == "extractive":
            for prompt in prompts:
                prompt["utterance"] = references["intent"][prompt["id"]]["utterance"]
    if any(not group for group in jobs.values()):
        raise ValueError("测试集为空")
    return jobs, references, hashes


class Device:
    def __init__(self, target, output):
        self.target, self.output = target, output

    def run(self, *args, timeout=30):
        result = subprocess.run(["hdc", "-t", self.target, *map(str, args)], capture_output=True, timeout=timeout)
        text = (result.stdout + result.stderr).decode("utf-8", "replace").strip()
        if result.returncode or "[Fail]" in text:
            raise RuntimeError(text or str(args))
        return text

    def shell(self, command):
        return self.run("shell", command)

    def app(self, command):
        return self.run("shell", "-b", BUNDLE, command)

    def send(self, path, remote):
        self.run("file", "send", "-b", BUNDLE, path.resolve(), remote, timeout=600)

    def stage_models(self, assets):
        hashes = {}
        for subdir, paths in assets.items():
            directory = f"{FILES}/models/{subdir}"
            self.app(f"mkdir -p {directory} && test -d {directory}")
            for path in paths:
                target = f"{directory}/{path.name}"
                with path.open("rb") as source:
                    digest = file_digest(source, "sha256").hexdigest()
                hashes[f"{subdir}/{path.name}"] = digest
                actual = self.app(f"test ! -f {target} || sha256sum {target}")
                if not actual.startswith(digest + " "):
                    print(f"正在上传 {path.name} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)
                    self.send(path, target)
                    if not self.app(f"sha256sum {target}").startswith(digest + " "):
                        raise RuntimeError(f"真机模型校验失败 {path.name}，重跑会补传")
        return hashes

    def layout(self):
        path = self.shell("uitest dumpLayout").split("saved to:")[-1].strip()
        local = self.output / "ui-layout.json"
        self.run("file", "recv", path, local)
        nodes = []
        stack = [read_json(local)]
        while stack:
            node = stack.pop()
            attrs = node.get("attributes", {})
            if re.findall(r"\d+", attrs.get("bounds", "")):
                nodes.append(attrs)
            stack.extend(node.get("children", []))
        return nodes

    def tap(self, node):
        x0, y0, x1, y1 = map(int, re.findall(r"\d+", node["bounds"]))
        self.shell(f"uitest uiInput click {(x0 + x1) // 2} {(y0 + y1) // 2}")
        time.sleep(.55)

    def start_job(self):
        def find(nodes, name):
            return next((node for node in nodes if node.get("text", "").startswith(name)), None)

        for _ in range(12):
            nodes = self.layout()
            button = find(nodes, "运行真实 GGUF 回归")
            if button:
                self.tap(button)
                return
            if find(nodes, "性能仪表盘") or find(nodes, "导出"):
                scroll = next((node for node in nodes if node.get("type") == "Scroll" and
                               node.get("scrollable") == "true"), None)
                if scroll:
                    x0, y0, x1, y1 = map(int, re.findall(r"\d+", scroll["bounds"]))
                    x = (x0 + x1) // 2
                    self.shell(f"uitest uiInput swipe {x} {int(y0 + (y1-y0)*.90)} "
                               f"{x} {int(y0 + (y1-y0)*.20)} 450")
            elif find(nodes, "历史记录"):
                toggle = next((node for node in nodes if node.get("type") == "Toggle"), None)
                if toggle and toggle.get("checked") != "true":
                    self.tap(toggle)
                close = find(nodes, "✕")
                if close:
                    self.tap(close)
            elif find(nodes, "RTF"):
                self.tap(find(nodes, "RTF"))
            elif find(nodes, "☰"):
                self.tap(find(nodes, "☰"))
            time.sleep(.25)
        raise RuntimeError("找不到开发者面板的真实 GGUF 回归按钮。请解锁手机并保持 App 前台")


def build_hap(args, output):
    if args.skip_build:
        if not args.hap.is_file():
            raise ValueError(f"找不到签名 HAP {args.hap}")
        return
    de = args.deveco
    if not (de / "tools/hvigor/bin/hvigorw.js").is_file():
        raise ValueError("找不到 DevEco Studio，可用 --deveco 指定安装目录")
    import os
    env = dict(os.environ, JAVA_HOME=str(de / "jbr"), DEVECO_SDK_HOME=str(de / "sdk"))
    env["PATH"] = str(de / "jbr/bin") + os.pathsep + env["PATH"]
    log = output / "build.log"
    with log.open("wb") as sink:
        code = subprocess.run([str(de / "tools/node/node.exe"), str(de / "tools/hvigor/bin/hvigorw.js"),
                               "--mode", "module", "-p", "module=entry@default", "-p", "product=default",
                               "-p", "buildMode=debug", "assembleHap", "--no-daemon"],
                              cwd=ROOT, env=env, stdout=sink, stderr=subprocess.STDOUT, timeout=600).returncode
    if code or not args.hap.is_file():
        raise RuntimeError(f"签名 HAP 构建失败或找不到产物，见 {log}")


def evaluate(data, jobs, refs):
    scored = {}
    for suite in jobs:
        if suite == "asr":
            current = data[suite]["results"]
            keys = list(jobs[suite])
            if len(current) != len(keys):
                raise ValueError("ASR 输出条数与测试集不符")
            rows = []
            for key, item in zip(keys, current):
                gold = refs[suite][key]["ref"]
                s, d, i, n = asr.edit_distance_ops(asr.normalize(gold), asr.normalize(item["text"]))
                rows.append(dict(item, id=key, reference=gold, edits=s + d + i, chars=n,
                                 speaker=refs[suite][key]["speaker_id"], length=refs[suite][key]["length_bin"]))
            old = [refs[suite][key] for key in keys]
            metrics = {"cer": sum(r["edits"] for r in rows) / sum(r["chars"] for r in rows),
                       "sentence_acc": sum(r["edits"] == 0 for r in rows) / len(rows),
                       "decode_ms_p50": median(r["elapsed_ms"] for r in rows),
                       "rtf": sum(r["elapsed_ms"] for r in rows) / (1000 * sum(r["audio_s"] for r in rows)),
                       "recognizer_init_ms": data[suite]["init_ms"]}
            desktop = {"cer": sum(r["errors"] for r in old) / sum(r["N"] for r in old),
                       "sentence_acc": sum(r["errors"] == 0 for r in old) / len(old)}
        else:
            rows = data["intents"]
            extractive = data.get("intentProfile") == "app-extractive-v1"
            if [r["id"] for r in rows] != [r["id"] for r in jobs[suite]]:
                raise ValueError("意图输出 ID 与固定样本不符")
            counts = dict(correct=0, exact=0, hits=0, gold=0, predicted=0, strict=0, json_ok=0, recalled=0)
            legacy = counts.copy()
            for row in rows:
                ref = refs[suite][row["id"]]
                raw, slots = intent.parse_prediction(row["text"])
                row.update(category=raw if extractive else intent.canonicalize(raw, ref["candidates"]), slots=slots,
                           reference_category=ref["gold_category"], reference_slots=ref["gold_args"])
                gold = {(k, intent.norm_value(v)) for k, v in ref["gold_args"].items()}
                for target, category, values, response in (
                    (counts, row["category"], slots, row["text"]),
                    (legacy, ref["pred_category"], ref["pred_args"], ref["pred_raw"])
                ):
                    pred = {(k, intent.norm_value(v)) for k, v in values.items()}
                    correct = category == ref["gold_category"]
                    try:
                        obj = json.loads(response)
                    except json.JSONDecodeError:
                        obj = None
                    valid_json = isinstance(obj, dict) and isinstance(obj.get("category"), str) and isinstance(obj.get("args"), dict)
                    target["json_ok"] += valid_json
                    target["strict"] += valid_json and obj["category"] == ref["gold_category"]
                    target["recalled"] += ref["gold_category"] in ref["candidates"]
                    target["correct"] += correct
                    target["exact"] += correct and pred == gold
                    target["hits"] += len(pred & gold)
                    target["gold"] += len(gold)
                    target["predicted"] += len(pred)
            def score(c):
                return {"intent_acc": c["correct"] / len(rows), "em": c["exact"] / len(rows),
                        "arg_f1": 2 * c["hits"] / max(1, c["gold"] + c["predicted"]),
                        "strict_intent_acc": c["strict"] / len(rows), "json_rate": c["json_ok"] / len(rows),
                        "shortlist_recall": c["recalled"] / len(rows)}
            metrics, desktop = score(counts), score(legacy)
            if extractive:
                metrics.pop("shortlist_recall")
                metrics["model_load_ms"] = data["intentModelLoadMs"]
            else:
                first = [r["first_ms"] for r in rows if r["first_ms"] >= 0]
                metrics["ttft_ms_p50"] = median(first) if first else None
            metrics["elapsed_ms_p50"] = median(r["elapsed_ms"] for r in rows)
        scored[suite] = {"n": len(rows), "metrics": metrics, "desktop_reference": desktop, "rows": rows}
    return scored


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "asr", "intent"), default="all")
    p.add_argument("--limit", type=int, default=0, help="每套取前 N 条固定样本，0 为全部")
    p.add_argument("--audio-root", type=Path, help="WAV 文件搬迁后的根目录")
    p.add_argument("--asr-model", choices=("auto", "original", "onnx", "ort", "paraformer", "paraformer-preopt"),
                   default="paraformer", help="Paraformer 默认为原始 ONNX。paraformer-preopt 评估真机预优化 ONNX")
    p.add_argument("--llm", choices=("mnn", "gguf", "extractive"), default="mnn",
                   help="意图评估后端，extractive 为专用分类和原文抽参")
    p.add_argument("--device")
    p.add_argument("--deveco", type=Path, default=Path("D:/deveco/DevEco Studio"))
    p.add_argument("--hap", type=Path, default=DEFAULT_HAP)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--timeout", type=int, default=5400)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--freeze", action="store_true", help="确认本次结果后写入不存在的真机基线文件")
    args = p.parse_args()
    if args.limit < 0 or args.timeout <= 0:
        p.error("--limit 必须非负，--timeout 必须大于零")
    if args.hap.resolve() != DEFAULT_HAP.resolve() and not args.skip_build:
        p.error("指定自定义 --hap 时需加 --skip-build")
    if args.baseline and not args.freeze and not args.baseline.is_file():
        p.error("指定的真机基线文件不存在")
    args.baseline = args.baseline or FROZEN
    if args.freeze and (args.limit or args.baseline.exists()):
        p.error("冻结要求完整样本，且基线目标文件尚未存在")
    jobs, refs, fingerprints = load_inputs(args)
    assets = model_assets(args, jobs)
    output = OUTPUT / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    output.mkdir(parents=True)
    targets = subprocess.check_output(["hdc", "list", "targets"], timeout=15).decode().split()
    if not args.device and (len(targets) != 1 or targets == ["[Empty]"]):
        raise ValueError("请连接并解锁一台鸿蒙真机，多台设备时使用 --device")
    phone = Device(args.device or targets[0], output)
    print(f"结果目录 {output}", flush=True)
    print("正在构建签名 HAP…" if not args.skip_build else "正在使用已构建的 HAP…", flush=True)
    build_hap(args, output)
    if "install bundle successfully" not in phone.run("install", "-r", args.hap.resolve(), timeout=180):
        raise RuntimeError("调试 HAP 安装失败")
    if "intent" in jobs and args.llm == "gguf" and phone.app(f"test -s {FILES}/models/llm/model.gguf && echo GGUF") != "GGUF":
        raise ValueError("请先在 App 模型设置下载本地 GGUF")
    if phone.app(f"mkdir {WORK} && echo CREATED") != "CREATED":
        raise RuntimeError("真机已有 device-eval 工作目录，请确认没有另一轮评估在运行")
    job_id = uuid4().hex
    audio_files = []
    total = sum(map(len, jobs.values()))
    try:
        phone.shell(f"aa force-stop {BUNDLE}")
        model_hashes = phone.stage_models(assets)
        if "asr" in jobs:
            with tempfile.TemporaryDirectory(prefix="nativeai-eval-") as temp:
                audio_dir = Path(temp) / "wav"
                audio_dir.mkdir()
                for index, source in enumerate(jobs["asr"].values()):
                    name = f"{index:04}.wav"
                    shutil.copyfile(source, audio_dir / name)
                    audio_files.append(name)
                print(f"正在上送 {len(audio_files)} 段固定音频…", flush=True)
                phone.send(audio_dir, WORK + "/")
            count = phone.app(f"ls {WORK}/wav/*.wav | wc -l")
            if count.strip() != str(len(audio_files)):
                raise RuntimeError(f"真机 WAV 文件数异常 {count}")
        request = output / "job.json"
        write_json(request, {"id": job_id, "asrModel": args.asr_model, "llmBackend": args.llm, "audioFiles": audio_files,
                             "intents": jobs.get("intent", [])})
        phone.send(request, WORK + "/job.json")
        phone.shell(f"aa force-stop {BUNDLE}")
        phone.shell(f"aa start -a EntryAbility -b {BUNDLE}")
        time.sleep(2)
        phone.start_job()
        pid = phone.shell(f"pidof {BUNDLE}")
        def show_progress(done):
            filled = done * 20 // total
            bar = "=" * filled + "." * (20 - filled)
            print(f"仍在真机运行… [{bar}] {done}/{total} ({done / total:.1%})", flush=True)

        show_progress(0)
        deadline = time.monotonic() + args.timeout
        last = time.monotonic()
        while time.monotonic() < deadline:
            if phone.app(f"test -s {WORK}/result.json && echo READY") == "READY":
                phone.run("file", "recv", "-b", BUNDLE, WORK + "/result.json", output / "device-result.json")
                data = read_json(output / "device-result.json")
                if data["id"] != job_id or data["error"]:
                    raise RuntimeError(data["error"] or "真机结果不属于本次任务")
                expected_profile = "app-extractive-v1" if args.llm == "extractive" else f"app-{args.llm}-greedy-96"
                if "intent" in jobs and data.get("intentProfile") != expected_profile:
                    raise RuntimeError("签名 HAP 的意图评估配置不匹配，请重新构建")
                if "asr" in jobs and args.asr_model != "auto" and data.get("asr", {}).get("model") != args.asr_model:
                    raise RuntimeError("真机 ASR 实际载入的模型与指定模型不一致")
                print(f"真机评估完成 {total}/{total} (100%)", flush=True)
                break
            if time.monotonic() - last >= 10:
                if not pid or phone.shell(f"pidof {BUNDLE}") != pid:
                    raise RuntimeError("评估期间 App 进程退出或重启")
                progress = phone.app(f"test ! -f {WORK}/progress || cat {WORK}/progress")
                show_progress(min(total, int(progress)) if progress.isdecimal() else 0)
                last = time.monotonic()
            time.sleep(2)
        else:
            raise TimeoutError("真机评估超时")
    finally:
        phone.shell(f"aa force-stop {BUNDLE}")
        phone.app(f"rm -f {WORK}/job.json {WORK}/result.json {WORK}/result.json.tmp "
                  f"{WORK}/progress {WORK}/progress.tmp {WORK}/wav/*.wav")
        phone.app(f"rmdir {WORK}/wav {WORK}")
        phone.shell(f"aa start -a EntryAbility -b {BUNDLE}")
    result = {"protocol": 1, "device": phone.target, "firmware": phone.shell("param get const.product.software.version"),
              "fingerprints": fingerprints, "asr_model": data.get("asr", {}).get("model"), "model_sha256": model_hashes,
              "suites": evaluate(data, jobs, refs)}
    if result["asr_model"] == "paraformer-preopt":
        artifact = f"{FILES}/models/asr/paraformer/model.optimized.onnx"
        result["model_sha256"]["asr/paraformer/model.optimized.onnx"] = phone.app(f"sha256sum {artifact}").split()[0]
    if "intent" in jobs:
        if args.llm == "gguf":
            result["gguf_sha256"] = phone.app(f"sha256sum {FILES}/models/llm/model.gguf").split()[0]
        result["llm_backend"] = args.llm
        result["intent_profile"] = data["intentProfile"]
    previous = read_json(args.baseline) if args.baseline.exists() else None
    intent_protocol = ("意图直接对原句做分类和原文槽位抽取。elapsed_ms 为整条预测耗时。"
                       if args.llm == "extractive" else
                       "意图使用 Qwen2.5 1K 上下文和固定贪婪解码，最多生成 96 token。")
    lines = ["# 真机数据集评估", "", "桌面基线只比较同批样本的质量。延迟与 RTF 使用真机结果。",
             "ASR 直接读取 PCM。" + intent_protocol, ""]
    failed = False
    for suite, report in result["suites"].items():
        metrics = report["metrics"]
        same = previous and all(previous.get(key) == result[key] for key in ("protocol", "device", "firmware")) and (
            previous.get("fingerprints", {}).get(suite) == fingerprints[suite])
        compare = (previous["suites"][suite]["metrics"] if same else report["desktop_reference"])
        report["comparison"] = {"scope": "device" if same else "desktop_reference",
                                "baseline_metrics": compare,
                                "delta": {key: metrics[key] - value for key, value in compare.items()
                                          if value is not None and metrics.get(key) is not None}}
        key = "cer" if suite == "asr" else "intent_acc"
        if same:
            regressed = (metrics[key] - compare[key] > .01) if suite == "asr" else (compare[key] - metrics[key] > .02)
            report["comparison"]["gate_passed"] = not regressed
            failed |= regressed
        label = result["asr_model"] if suite == "asr" else result["llm_backend"].upper()
        lines.extend([f"## {suite.upper()} · {label} · {report['n']} 条", "",
                      f"对照口径 **{report['comparison']['scope']}**", "",
                      "| 指标 | 真机 | 对照 | 变化 |", "| --- | ---: | ---: | ---: |"])
        for name, value in metrics.items():
            prev = compare.get(name)
            delta = report["comparison"]["delta"].get(name)
            show = lambda x: f"{x:.4f}" if x is not None else "—"
            lines.append(f"| {name} | {show(value)} | {show(prev)} | {show(delta)} |")
        lines.append("")
        if same:
            threshold = "CER 上升超过 1 个百分点" if suite == "asr" else "意图准确率下降超过 2 个百分点"
            status = "未通过" if regressed else "通过"
            lines.extend([f"回归判定 **{status}**。失败阈值为{threshold}。", ""])
    if previous and any(report["comparison"]["scope"] != "device" for report in result["suites"].values()):
        lines += ["真机基线的设备、系统版本、测试协议或样本不匹配，相关套件仅显示桌面参考。", ""]
    write_json(output / "summary.json", result)
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    if args.freeze:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        with args.baseline.open("x", encoding="utf-8") as target:
            json.dump(result, target, ensure_ascii=False, indent=2)
    print("\n".join(lines))
    print(f"报告 {output / 'report.md'}")
    return int(failed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, KeyError, TimeoutError) as error:
        print(f"评估失败 {error}", file=sys.stderr)
        raise SystemExit(2)
