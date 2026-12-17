"""One reproducible HarmonyOS benchmark: fixed quality sets, LLM, TTS and mic startup."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import shlex
from statistics import mean, median
import subprocess
import tempfile
import time
from types import SimpleNamespace
from uuid import uuid4

from device_dataset_eval import (ROOT, BUNDLE, FILES, WORK, DEFAULT_HAP, Device,
                                 build_hap, model_assets, load_inputs, evaluate,
                                 fingerprint, read_json, write_json)

OUTPUT = ROOT / "performance/standard"
PROFILE = ROOT / "scripts/performance_profile.json"
BASELINE = OUTPUT / "baseline-v1.json"
PROTOCOL = 1


def sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def remote_model(phone, name):
    path = f"{FILES}/models/{name}"
    digest = phone.app(f"sha256sum {path}").split()[0]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise RuntimeError(f"Missing model: {name}")
    return {"sha256": digest, "bytes": int(phone.app(f"wc -c < {path}"))}


def temperature(phone):
    raw = phone.shell("hidumper -s ThermalService -a -t")
    readings = {name: int(value) / 1000 for name, value in re.findall(r"Type:\s*(\S+)\s+Temperature:\s*(-?\d+)", raw)}
    return {"celsius": readings, "raw": raw}


def optional_shell(phone, command):
    try:
        return phone.shell(command)
    except (RuntimeError, subprocess.SubprocessError) as error:
        return str(error)


def pss(phone, pid):
    line = re.search(r"^\s*Total\s+(\d+)", phone.shell(f"hidumper --mem {pid}"), re.M)
    if not line:
        raise RuntimeError("hidumper did not return process PSS")
    return int(line[1]) / 1024


def peak(samples):
    if not samples:
        raise RuntimeError("No valid PSS samples")
    return max(point[1] for point in samples)


@contextmanager
def capture(phone, pid, path):
    with path.open("wb") as sink:
        process = subprocess.Popen(["hdc", "-t", phone.target, "shell", "hilog", "-P", pid],
                                   stdout=sink, stderr=subprocess.STDOUT)
        try:
            time.sleep(.4)
            yield
        finally:
            process.terminate()
            process.wait(timeout=10)


def restart(phone):
    phone.shell(f"aa force-stop {BUNDLE}")
    phone.shell(f"aa start -a EntryAbility -b {BUNDLE}")
    time.sleep(2)
    pid = phone.shell(f"pidof {BUNDLE}")
    if not pid.isdecimal():
        raise RuntimeError("App failed to start")
    return pid


def run_job(phone, folder, job, audio_paths=(), sample_pss=False, timeout=5400):
    folder.mkdir(parents=True, exist_ok=True)
    job = {"id": uuid4().hex, "asrModel": "paraformer-preopt", "llmBackend": "gguf",
           "intents": [], "audioFiles": [], **job}
    if phone.app(f"mkdir {WORK} && echo CREATED") != "CREATED":
        raise RuntimeError("Another device-eval job exists; finish it before starting")
    samples = []
    try:
        phone.shell(f"aa force-stop {BUNDLE}")
        if audio_paths:
            with tempfile.TemporaryDirectory(prefix="nativeai-perf-") as temp:
                directory = Path(temp) / "wav"
                directory.mkdir()
                for i, source in enumerate(audio_paths):
                    name = f"{i:04}.wav"
                    shutil.copyfile(source, directory / name)
                    job["audioFiles"].append(name)
                phone.send(directory, WORK + "/")
        write_json(folder / "job.json", job)
        phone.send(folder / "job.json", WORK + "/job.json")
        pid = restart(phone)
        total = len(job["intents"]) + len(job["audioFiles"]) + len(job.get("ttsTexts", []))
        with capture(phone, pid, folder / "hilog.log"):
            phone.start_job()
            start = time.monotonic()
            last_progress = 0.0
            while time.monotonic() - start < timeout:
                elapsed = time.monotonic() - start
                if sample_pss:
                    samples.append([round(elapsed, 3), pss(phone, pid)])
                if phone.app(f"test -s {WORK}/result.json && echo READY") == "READY":
                    phone.run("file", "recv", "-b", BUNDLE, WORK + "/result.json", folder / "result.json")
                    result = read_json(folder / "result.json")
                    if result["id"] != job["id"] or result["error"]:
                        raise RuntimeError(result["error"] or "Unexpected result id")
                    print(f"{folder.name}: {total}/{total} complete", flush=True)
                    break
                if elapsed - last_progress >= 10:
                    if phone.shell(f"pidof {BUNDLE}") != pid:
                        raise RuntimeError("Benchmark app restarted")
                    progress = phone.app(f"test ! -f {WORK}/progress || cat {WORK}/progress")
                    print(f"{folder.name}: {progress or '?'} / {total}", flush=True)
                    last_progress = elapsed
                time.sleep(max(0.0, (1.0 if sample_pss else 2.0) - (time.monotonic() - start - elapsed)))
            else:
                raise TimeoutError(f"{folder.name} timed out")
        write_json(folder / "pss.json", samples)
        return result, (folder / "hilog.log").read_text(encoding="utf-8", errors="replace"), samples
    finally:
        phone.shell(f"aa force-stop {BUNDLE}")
        phone.app(f"rm -f {WORK}/job.json {WORK}/result.json {WORK}/result.json.tmp "
                  f"{WORK}/progress {WORK}/progress.tmp {WORK}/wav/*.wav")
        phone.app(f"rmdir {WORK}/wav {WORK}")


def p95(values):
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]


def fixed_cases(profile, smoke):
    warm, count = (1, 2) if smoke else (profile["warmup128"], profile["samples128"])
    cases = [{**profile["llm128"], "id": f"short-{i}", "reusePrefix": False}
             for i in range(warm + count)]
    long = profile["llm_long"]
    long_warm, long_count = (0, 1) if smoke else (profile["warmup_long"], profile["samples_long"])
    cases.extend({"id": f"long-{i}", "prompt": " ".join([long["repeat_word"]] * long["repeat_count"]),
                  "history": long["history"], "diagnosticTokens": long["decode_tokens"]}
                 for i in range(long_warm + long_count))
    cases.extend(profile["prefix"])
    return cases, warm, count, long_warm, long_count


def llm_suite(phone, folder, profile, smoke):
    cases, warm, count, long_warm, long_count = fixed_cases(profile, smoke)
    result, logs, _ = run_job(phone, folder, {"intents": cases, "collectMetrics": True})
    rows = result["intents"]
    if [r["id"] for r in rows] != [c["id"] for c in cases]:
        raise RuntimeError("LLM benchmark sample ids mismatch")
    config = re.search(r"GGUF initialized: ctx=(\d+) batch=(\d+) threads=(\d+)", logs)
    expected = (profile["model_context"], profile["llm_batch"], profile["llm_threads"])
    if not config or tuple(map(int, config.groups())) != expected:
        raise RuntimeError(f"LLM runtime config mismatch, expected {expected}")
    for row in rows:
        if row["first_ms"] <= 0 or row["prefill_ms"] <= 0 or row["prompt_tokens"] <= 0:
            raise RuntimeError(f"Incomplete LLM measurements: {row['id']}")
    short_all = rows[:warm + count]
    short = short_all[warm:]
    long_all = rows[warm + count:warm + count + long_warm + long_count]
    long = long_all[long_warm:]
    for row in short_all:
        if row["prompt_tokens"] != 128:
            raise RuntimeError(f"Expected 128 prompt tokens, got {row['prompt_tokens']}")
    for row in long_all:
        if (row["prompt_tokens"], row["generated_tokens"]) != (profile["llm_long"]["input_tokens"], profile["llm_long"]["decode_tokens"]):
            raise RuntimeError(f"Long workload token mismatch: {row['prompt_tokens']} + {row['generated_tokens']}")
    prefills = re.findall(r"GGUF prefix: total=(\d+) reused=(\d+) prefill=([\d.]+) ms", logs)
    if len(prefills) != len(cases):
        raise RuntimeError("Missing LLM native prefill rows")
    for row, native in zip(rows, prefills):
        if int(native[0]) != row["prompt_tokens"]:
            raise RuntimeError("Native and app prompt-token count mismatch")
        row["reused_tokens"] = int(native[1])
    if any(row["reused_tokens"] != 0 for row in short_all + long_all):
        raise RuntimeError("Unexpected KV reuse in full-prefill workload")
    lookup = {r["id"]: r for r in rows}
    followup = [lookup[key]["first_ms"] for key in ("ab-hit-followup", "ba-hit-followup")]
    base = [lookup[key]["first_ms"] for key in ("ab-base-followup", "ba-base-followup")]
    for key in ("ab-hit-followup", "ba-hit-followup"):
        if lookup[key]["reused_tokens"] <= 0:
            raise RuntimeError("Followup did not hit the prompt cache")
    matches = sum(lookup[f"{order}-base-{name}"]["text"] == lookup[f"{order}-hit-{name}"]["text"]
                  for order in ("ab", "ba") for name in ("seed", "repeat", "followup", "edited", "different"))
    # PSS sampling via hidumper runs only in a separate memory pass so that
    # system inspection cannot perturb the timed requests.
    memory_cases = [{**cases[0], "id": "memory-128"}, {**cases[warm + count], "id": "memory-768"}]
    memory_result, _, samples = run_job(phone, folder / "memory-pass",
        {"intents": memory_cases, "collectMetrics": True}, sample_pss=True)
    if [r["prompt_tokens"] for r in memory_result["intents"]] != [128, 768] or memory_result["intents"][-1]["generated_tokens"] != 256:
        raise RuntimeError("Memory pass workload mismatch")
    metrics = {
        "gguf_128_ttft_ms_p50": median(r["first_ms"] for r in short),
        "gguf_128_ttft_ms_p95": p95([r["first_ms"] for r in short]),
        "gguf_128_prefill_ms_p50": median(r["prefill_ms"] for r in short),
        "gguf_128_prefill_tps": 128000 / median(r["prefill_ms"] for r in short),
        "gguf_128_decode_tps_avg": mean(r["decode_tps"] for r in short),
        "gguf_768_prefill_tps": 768000 / median(r["prefill_ms"] for r in long),
        "gguf_256_decode_tps_avg": mean(r["decode_tps"] for r in long),
        "gguf_followup_ttft_ms_p50": median(followup),
        "gguf_followup_no_reuse_ttft_ms_p50": median(base),
        "gguf_prefix_output_match_pct": matches * 10,
        "gguf_sampled_peak_pss_mib": peak(samples),
    }
    write_json(folder / "observations.json", rows)
    return {"metrics": metrics, "fingerprint": fingerprint(cases), "output_fingerprint": fingerprint([r["text"] for r in short]),
            "output_tokens": [r["generated_tokens"] for r in short], "pss_samples": len(samples)}


def timestamp(line):
    return datetime.strptime(str(datetime.now().year) + "-" + line[:18], "%Y-%m-%d %H:%M:%S.%f")


def tts_suite(phone, folder, profile, smoke):
    repetitions = 2 if smoke else 1 + profile["tts_warm_samples"]
    texts = [profile["tts_text"]] * repetitions
    result, logs, _ = run_job(phone, folder, {"ttsTexts": texts})
    observations = result.get("tts", [])
    if len(observations) != repetitions:
        raise RuntimeError("Fixed TTS playback did not complete")
    rate = re.search(r"ohos_TTS_ENGINE: created in (\d+) ms, sr=(\d+)", logs)
    model = re.search(r"ohos_TTS_ENGINE: loading (.+)$", logs, re.M)
    if not rate or not model or "Matcha+Vocos" not in model[1] or int(rate[2]) != 16000:
        raise RuntimeError("Expected Matcha + Vocos 16 kHz runtime")
    rows = []
    for observation in observations:
        epoch = observation["index"]
        starts = [i for i,line in enumerate(logs.splitlines()) if line.endswith(f"OHOS_PERF_JOB: tts begin epoch={epoch}")]
        ends = [i for i,line in enumerate(logs.splitlines()) if line.endswith(f"OHOS_PERF_JOB: tts end epoch={epoch}")]
        if len(starts) != 1 or len(ends) != 1 or ends[0] <= starts[0]:
            raise RuntimeError(f"Missing TTS episode {epoch}")
        lines = logs.splitlines()[starts[0]:ends[0]+1]
        content = "\n".join(lines)
        if re.search(r"OHOS_ai_TTS: error=|OHOS_ai_TTS_WRITE_ERR|renderer drain failed", content):
            raise RuntimeError(f"TTS player error in episode {epoch}")
        first = next((line for line in lines if "OHOS_REPLY_SPEECH: first PCM written" in line), None)
        synth = next((line for line in lines if "OHOS_REPLY_SPEECH: synthesize" in line), None)
        generation_ms = [int(x) for x in re.findall(r"ohos_TTS streaming done: \d+ chunks, (\d+) ms", content)]
        pcm = [int(x) for x in re.findall(r"ohos_TTS streaming chunk #\d+: (\d+) samples", content)]
        played = re.search(r"all (\d+) sentences played", content)
        if not first or not synth or not pcm or len(generation_ms) != observation["segments"] or not played or int(played[1]) != observation["segments"]:
            raise RuntimeError(f"Incomplete TTS episode {epoch}")
        audio_ms = sum(pcm) * 1000.0 / int(rate[2])
        gaps = [int(x) for x in re.findall(r"renderer write gap epoch=\d+ ms=(\d+)", content)]
        rows.append({**observation, "first_pcm_ms": (timestamp(first)-timestamp(synth)).total_seconds()*1000,
                     "rtf": sum(generation_ms)/audio_ms, "audio_ms": audio_ms, "gaps_ms": gaps})
    write_json(folder / "observations.json", rows)
    warm = rows[1:]
    memory_result, memory_logs, samples = run_job(phone, folder / "memory-pass", {"ttsTexts": [texts[0]]}, sample_pss=True)
    if len(memory_result["tts"]) != 1 or "first PCM written" not in memory_logs or re.search(
            r"OHOS_ai_TTS: error=|OHOS_ai_TTS_WRITE_ERR|renderer drain failed", memory_logs):
        raise RuntimeError("TTS memory pass failed")
    metrics = {"tts_init_ms": int(rate[1]), "tts_cold_first_pcm_ms": rows[0]["first_pcm_ms"],
               "tts_warm_first_pcm_ms_p50": median(r["first_pcm_ms"] for r in warm),
               "tts_warm_rtf_p50": median(r["rtf"] for r in warm),
               "tts_warm_write_gaps_per_run": mean(len(r["gaps_ms"]) for r in warm),
               "tts_sampled_peak_pss_mib": peak(samples)}
    return {"metrics": metrics, "fingerprint": fingerprint(texts), "pss_samples": len(samples)}


def wait_log(path, pattern, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        logs = path.read_text(encoding="utf-8", errors="replace")
        match = re.search(pattern, logs)
        if match:
            return match, logs
        time.sleep(.3)
    raise RuntimeError(f"Missing event: {pattern}")


def conversation(phone, path, prompt, pid, sample_memory=False):
    wait_log(path, r"OHOS_TTS_PRELOAD: ready=1", 45)
    button = next((n for n in phone.layout() if n.get("text") == "⌨"), None)
    if not button:
        raise RuntimeError("Continuous conversation keyboard entry missing")
    if "OHOS_REPLY_SPEECH: first PCM written" in path.read_text(encoding="utf-8", errors="replace"):
        raise RuntimeError("Unexpected audio response before the fixed request")
    phone.tap(button)
    field = next(n for n in phone.layout() if n.get("type") == "TextArea")
    x0, y0, x1, y1 = map(int, re.findall(r"\d+", field["bounds"]))
    phone.shell(f"uitest uiInput inputText {(x0+x1)//2} {(y0+y1)//2} {shlex.quote(prompt)}")
    time.sleep(.5)
    send = next(n for n in phone.layout() if n.get("text") == "↑")
    phone.tap(send)
    sampled = []
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        tick = time.monotonic()
        if sample_memory:
            sampled.append(pss(phone, pid))
        logs = path.read_text(encoding="utf-8", errors="replace")
        if "sentences played" in logs:
            break
        time.sleep(max(0.0, 1.0 - (time.monotonic() - tick)))
    else:
        raise RuntimeError("Conversation playback did not complete")
    lines = logs.splitlines()
    submitted = next(line for line in lines if "OHOS_FLOW: sendTextMsg" in line and prompt in line and "fullDuplex=true" in line)
    if not re.search(r"OHOS_ROUTE: .*target=local", logs):
        raise RuntimeError("Conversation did not use the local GGUF route")
    first = next(line for line in lines if "OHOS_REPLY_SPEECH: first PCM written" in line)
    completed = next(line for line in lines if "OHOS_REPLY_SPEECH: LLM complete" in line)
    played = next(line for line in lines if "sentences played" in line)
    if re.search(r"OHOS_ai_TTS: error=|OHOS_ai_TTS_WRITE_ERR|renderer drain failed", logs):
        raise RuntimeError("Conversation playback error")
    spoken = re.findall(r"ohos_TTS ctx: text=(.*?), modelDir=", logs)
    prompt_tokens = re.search(r"GGUF prefix: total=(\d+) reused=(\d+)", logs)
    if not spoken:
        raise RuntimeError("Missing conversation text segments")
    gaps = [int(x) for x in re.findall(r"renderer write gap epoch=\d+ ms=(\d+)", logs)]
    result = {"request_to_pcm_ms": (timestamp(first)-timestamp(submitted)).total_seconds()*1000,
            "first_pcm_lead_ms": (timestamp(completed)-timestamp(first)).total_seconds()*1000,
            "request_to_played_ms": (timestamp(played)-timestamp(submitted)).total_seconds()*1000,
            "output_fingerprint": fingerprint(spoken), "output_chars": sum(map(len, spoken)),
            "prompt_tokens": int(prompt_tokens[1]) if prompt_tokens else None,
            "reused_tokens": int(prompt_tokens[2]) if prompt_tokens else None,
            "write_gaps": len(gaps)}
    if sample_memory:
        result.update(sampled_peak_pss_mib=max(sampled), pss_samples=len(sampled))
    return result


def voice_suite(phone, folder, profile, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    prompts = [profile["conversation_short"]] if smoke else (
        [profile["conversation_long"]] * 3 + [profile["conversation_short"]] * 2)
    memory = None
    # A sixth (or second in smoke mode) long conversation is sampled for memory only.
    planned = prompts + [profile["conversation_long"] if not smoke else profile["conversation_short"]]
    for index, prompt in enumerate(planned):
        memory_only = index == len(prompts)
        pid = restart(phone)
        path = folder / f"open-{index+1}.log"
        try:
            with capture(phone, pid, path):
                nodes = phone.layout()
                button = next((n for n in nodes if n.get("text") == "连续"), None)
                if not button or not any("Paraformer" in n.get("text", "") for n in nodes):
                    raise RuntimeError("Unlock the phone and select Paraformer before the benchmark")
                if not any(n.get("text") == "本机 GGUF" for n in nodes):
                    raise RuntimeError("Select the local-only GGUF route before conversation tests")
                phone.tap(button)
                listening, _ = wait_log(path, r"OHOS_VOICE_READY: listening after (\d+)ms", 30)
                engine, logs = wait_log(path, r"OHOS_VOICE_READY: engine ready after (\d+)ms", 30)
                if "Paraformer recognizer created OK" not in logs:
                    raise RuntimeError("Expected Paraformer recognizer")
                ready_pss = pss(phone, pid)
                data = conversation(phone, path, prompt, pid, memory_only)
                if memory_only:
                    memory = data
                else:
                    rows.append({"prompt": prompt, "mic_ms": int(listening[1]), "asr_ms": int(engine[1]),
                                 "ready_pss_mib": ready_pss, **data})
        finally:
            phone.shell(f"aa force-stop {BUNDLE}")
        print(f"voice: {index+1}/{len(planned)}", flush=True)
    if memory is None:
        raise RuntimeError("Full-stack memory pass missing")
    write_json(folder / "observations.json", {"timing": rows, "memory": memory})
    metrics = {"mic_ready_ms_p50": median(r["mic_ms"] for r in rows),
               "asr_ready_ms_p50": median(r["asr_ms"] for r in rows),
               "asr_ready_pss_mib_p50": median(r["ready_pss_mib"] for r in rows)}
    metrics["conversation_sampled_peak_pss_mib"] = memory["sampled_peak_pss_mib"]
    for kind in ("short", "long"):
        cases = [r for r in rows if r["prompt"] == profile["conversation_" + kind]]
        if not cases:
            continue
        for key in ("request_to_pcm_ms", "first_pcm_lead_ms", "request_to_played_ms", "write_gaps"):
            metrics[f"conversation_{kind}_{key}_p50"] = median(r[key] for r in cases)
    return {"metrics": metrics, "fingerprint": fingerprint({"open": "cold-process-continuous", "prompts": prompts}),
            "output_fingerprint": fingerprint([r["output_fingerprint"] for r in rows] + [memory["output_fingerprint"]]),
            "output_chars": [r["output_chars"] for r in rows]}


def quality_suite(phone, folder, jobs, refs, hashes):
    result, _, _ = run_job(phone, folder, {"llmBackend": "extractive", "intents": jobs["intent"]}, list(jobs["asr"].values()))
    if result.get("intentProfile") != "app-extractive-v1" or result.get("asr", {}).get("model") != "paraformer-preopt":
        raise RuntimeError("Unexpected ASR/intent runtime profile")
    scored = evaluate(result, jobs, refs)
    write_json(folder / "scored.json", scored)
    a, i = scored["asr"]["metrics"], scored["intent"]["metrics"]
    return {"metrics": {"asr_cer_pct": a["cer"]*100, "asr_sentence_acc_pct": a["sentence_acc"]*100,
                        "asr_decode_ms_p50": a["decode_ms_p50"], "asr_rtf": a["rtf"],
                        "asr_recognizer_init_ms": a["recognizer_init_ms"],
                        "intent_acc_pct": i["intent_acc"]*100, "intent_em_pct": i["em"]*100,
                        "intent_arg_f1_pct": i["arg_f1"]*100, "intent_elapsed_ms_p50": i["elapsed_ms_p50"]},
            "fingerprint": fingerprint({"inputs": hashes, "intent_labels": {
                r["id"]: {"category": refs["intent"][r["id"]]["gold_category"],
                          "args": refs["intent"][r["id"]]["gold_args"]}
                for r in jobs["intent"]}}),
            "counts": {name: score["n"] for name, score in scored.items()}}


def report(result, baseline):
    lines = ["# 标准真机性能回归", "", f"设备 `{result['device']}` · `{result['firmware']}` · 口径 v{PROTOCOL}", "",
             f"基线 `{baseline['run']}`" if baseline else "暂无同口径基线，本报告为首次测量。", ""]
    comparable = baseline and all(result[key] == baseline.get(key) for key in ("protocol", "device", "firmware", "profile", "method_sha256"))
    if baseline and not comparable:
        lines += ["**设备、固件或测试配置改变，暂停数值对比。**", ""]
    if baseline:
        changed = sorted(key for key, value in result["models"].items() if key in baseline["models"] and value != baseline["models"][key])
        if changed:
            lines += ["模型文件发生变化（允许比较相同业务负载，需结合质量指标判断）：" + ", ".join(changed), ""]
    any_failure = False
    for section, data in result["suites"].items():
        prior = baseline.get("suites", {}).get(section) if comparable else None
        if prior and prior["fingerprint"] != data["fingerprint"]:
            prior = None
            lines += [f"**{section} 的测试文本、数据集或次数发生变化，暂停本组对比。**", ""]
        sensor = result["thermal"][section]
        start_temp = sensor["before"]["celsius"].get("system_h")
        end_temp = sensor["after"]["celsius"].get("system_h")
        if start_temp is not None and end_temp is not None:
            lines += [f"system_h 温度：{start_temp:.1f} → {end_temp:.1f} °C。", ""]
        thermal_changed = False
        if prior:
            old_temp = baseline.get("thermal", {}).get(section, {}).get("before", {}).get("celsius", {}).get("system_h")
            thermal_changed = old_temp is not None and start_temp is not None and abs(start_temp-old_temp) >= 5
            if thermal_changed:
                lines += [f"本轮起始温度与基线相差 {start_temp-old_temp:+.1f} °C，暂停计算时延和吞吐变化比例。", ""]
        lines += [f"## {section}", "", "| 指标 | 基线 | 当前 | 变化 |", "| --- | ---: | ---: | ---: |"]
        output_changed = prior and prior.get("output_fingerprint") != data.get("output_fingerprint")
        for name, value in data["metrics"].items():
            old = prior["metrics"].get(name) if prior else None
            delta = "—"
            same_output_load = not output_changed or not (name.startswith("conversation_") or name == "gguf_128_decode_tps_avg")
            same_thermal = not thermal_changed or name.endswith(("_pct", "_mib"))
            if old is not None and same_output_load and same_thermal:
                delta = f"{value-old:+.2f}pp" if name.endswith("_pct") else (f"{(value-old)/old*100:+.1f}%" if old else f"{value-old:+.2f}")
            lines.append(f"| {name} | {f'{old:.3f}' if old is not None else '—'} | {value:.3f} | {delta} |")
        lines.append("")
        if output_changed:
            lines += ["**真实回复内容发生变化，相关 Decode 或端到端指标仅展示数值，暂停计算严格变化比例。**", ""]
        if section == "llm" and data["metrics"]["gguf_prefix_output_match_pct"] != 100:
            any_failure = True
            lines += ["**KV 前缀复用配对输出不一致。**", ""]
        if prior and section == "quality":
            a,b = prior["metrics"],data["metrics"]
            failed = b["asr_cer_pct"] - a["asr_cer_pct"] > 1 or a["intent_acc_pct"] - b["intent_acc_pct"] > 2
            any_failure |= failed
            lines += [f"质量回归 {'未通过' if failed else '通过'}（沿用 CER +1pp、意图准确率 −2pp 阈值）。", ""]
    lines += ["延迟和吞吐来自独立计时轮；PSS 峰值来自单独内存采样轮，避免 hidumper 干扰性能测量。",
              "设备温控快照、模型 SHA-256、构建指纹、每组原始数据和 PSS 采样保存在本次目录。", ""]
    return "\n".join(lines), any_failure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("all", "quality", "llm", "tts", "voice"), default="all")
    p.add_argument("--smoke", action="store_true", help="缩短样本量，仅验证流程，不冻结基线")
    p.add_argument("--device")
    p.add_argument("--audio-root", type=Path)
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--hap", type=Path, default=DEFAULT_HAP)
    p.add_argument("--deveco", type=Path, default=Path("D:/deveco/DevEco Studio"))
    p.add_argument("--baseline", type=Path, default=BASELINE)
    args = p.parse_args()
    if args.hap.resolve() != DEFAULT_HAP.resolve() and not args.skip_build:
        p.error("A custom --hap requires --skip-build")
    profile = read_json(PROFILE)
    targets = subprocess.check_output(["hdc", "list", "targets"], timeout=15).decode().split()
    if not args.device and (len(targets) != 1 or targets == ["[Empty]"]):
        p.error("Connect exactly one unlocked HarmonyOS device, or pass --device")
    folder = OUTPUT / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    folder.mkdir(parents=True)
    print(f"Output: {folder}", flush=True)
    phone = Device(args.device or targets[0], folder)
    selected = ("quality", "llm", "tts", "voice") if args.suite == "all" else (args.suite,)
    quality_args = SimpleNamespace(suite="all", limit=3 if args.smoke else 0, audio_root=args.audio_root,
                                   asr_model="paraformer-preopt", llm="extractive")
    if "quality" in selected:
        jobs, refs, hashes = load_inputs(quality_args)
        assets = model_assets(quality_args, jobs)
        if not args.smoke and (len(jobs["asr"]) != 500 or len(jobs["intent"]) != 400):
            raise RuntimeError("Expected frozen 500 ASR / 400 intent items")
    else:
        assets = {}
    build_hap(args, folder)
    if "install bundle successfully" not in phone.run("install", "-r", args.hap.resolve(), timeout=180):
        raise RuntimeError("HAP installation failed")
    print(phone.shell("power-shell timeout -o 1800000"), flush=True)
    try:
        phone.shell("power-shell wakeup")
        return run_measurements(args, profile, phone, folder, selected, assets,
                                jobs if "quality" in selected else None,
                                refs if "quality" in selected else None,
                                hashes if "quality" in selected else None)
    finally:
        print(optional_shell(phone, "power-shell timeout -r"), flush=True)


def run_measurements(args, profile, phone, folder, selected, assets, jobs, refs, hashes):
    result = {"protocol": PROTOCOL, "run": folder.name, "device": phone.target,
              "firmware": phone.shell("param get const.product.software.version"),
              "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
              "hap_sha256": sha(args.hap), "profile": fingerprint({"fixture": profile, "smoke": args.smoke}),
              "method_sha256": fingerprint({str(path.relative_to(ROOT)): sha(path) for path in (
                  Path(__file__).resolve(), ROOT / "scripts/device_dataset_eval.py",
                  ROOT / "scripts/asr_golden_eval.py", ROOT / "scripts/intent_gguf_eval.py",
                  ROOT / "entry/src/main/ets/utils/DeviceDatasetRunner.ts")}),
              "source_diff_sha256": fingerprint(subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT).hex()),
              "hardware": {"model": optional_shell(phone, "param get const.product.model"),
                           "abi": optional_shell(phone, "param get const.product.cpu.abilist"),
                           "cpu_governor": optional_shell(phone, "cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor")},
              "smoke": args.smoke, "models": {}, "suites": {}, "thermal": {}}
    phone.shell(f"aa force-stop {BUNDLE}")
    phone.stage_models(assets)
    restart(phone)
    # Wait for sandbox model installation to finish before measuring cold process startup.
    for _ in range(40):
        if phone.app(f"test -s {FILES}/models/tts/matcha/files.txt && echo READY") == "READY":
            break
        time.sleep(.5)
    if "llm" in selected or "voice" in selected:
        result["models"]["llm/model.gguf"] = remote_model(phone, "llm/model.gguf")
    if "tts" in selected or "voice" in selected:
        for name in ("model-steps-3.onnx", "vocos-16khz-univ.onnx", "files.txt", "tokens.txt", "lexicon.txt"):
            key = "tts/matcha/" + name
            result["models"][key] = remote_model(phone, key)
    if "voice" in selected and "quality" not in selected:
        for name in ("model.int8.onnx", "model.optimized.onnx", "tokens.txt"):
            key = "asr/paraformer/" + name
            result["models"][key] = remote_model(phone, key)
    try:
        for section in selected:
            print(f"Running {section} ...", flush=True)
            result["thermal"][section] = {"before": temperature(phone)}
            if section == "quality":
                data = quality_suite(phone, folder / section, jobs, refs, hashes)
                for subdir, paths in assets.items():
                    for path in paths:
                        key = f"{subdir}/{path.name}"
                        result["models"][key] = remote_model(phone, key)
                key = "asr/paraformer/model.optimized.onnx"
                result["models"][key] = remote_model(phone, key)
            elif section == "llm":
                data = llm_suite(phone, folder / section, profile, args.smoke)
                data["metrics"]["gguf_file_mib"] = result["models"]["llm/model.gguf"]["bytes"] / 2**20
            elif section == "tts":
                data = tts_suite(phone, folder / section, profile, args.smoke)
            else:
                data = voice_suite(phone, folder / section, profile, args.smoke)
            result["suites"][section] = data
            result["thermal"][section]["after"] = temperature(phone)
            write_json(folder / "summary.json", result)
    finally:
        restart(phone)
    baseline = read_json(args.baseline) if args.baseline.exists() else None
    markdown, failed = report(result, baseline)
    (folder / "report.md").write_text(markdown, encoding="utf-8")
    if not baseline and args.suite == "all" and not args.smoke and not failed:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        with args.baseline.open("x", encoding="utf-8") as target:
            json.dump(result, target, ensure_ascii=False, indent=2)
        print(f"Frozen first full baseline: {args.baseline}")
    print(markdown)
    print(f"Report: {folder / 'report.md'}")
    return int(failed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Benchmark failed: {error}")
