"""Run the bounded LM Studio literary pilot on the Windows host."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.request import Request, urlopen

from book_recommender.literary_core import (
    JUDGE_SCHEMA, MICROGENRES, PROFILE_VERSION, PROMPTS, PROPOSAL_SCHEMA, style, supported_labels,
)


def memory():
    value = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).splitlines()[0]
    return tuple(map(int, value.split(",")))


def completion(model, prompt, data, schema, timeout):
    headers = {"Content-Type": "application/json"}
    if token := os.environ.get("LM_API_TOKEN"):
        headers["Authorization"] = "Bearer " + token
    data = json.dumps({
        "model": model, "temperature": 0, "max_tokens": 700, "reasoning_effort": "none",
        "messages": [{"role": "system", "content": prompt},
                     {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "literary_pilot", "strict": True, "schema": schema,
        }},
    }).encode()
    request = Request("http://127.0.0.1:1234/v1/chat/completions", data=data, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        message = json.load(response)["choices"][0]["message"]
    return json.loads(message["content"])


def run(cases, output, model):
    started = time.monotonic()
    initial, total = memory()
    limit = total // 2
    observed = [initial]
    monitor_errors = []
    stop = threading.Event()

    def monitor():
        while not stop.wait(1):
            try:
                observed.append(memory()[0])
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                monitor_errors.append(type(error).__name__)
                break

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    profiles = []

    def snapshot():
        return {
            "version": PROFILE_VERSION, "model": model, "liwc": "deferred",
            "gpu_total_mib": total, "initial_vram_mib": initial, "peak_vram_mib": max(observed),
            "vram_limit_mib": limit, "elapsed_seconds": round(time.monotonic() - started, 2),
            "telemetry_errors": monitor_errors, "profiles": profiles,
        }

    def save():
        temporary = output.with_suffix(".partial")
        temporary.write_text(json.dumps(snapshot(), ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output)

    try:
        for case in cases:
            if time.monotonic() - started >= 1800:
                break
            features = style([item["body"] for item in case["passages"]], case["lang"])
            status, received = "insufficient_evidence", []
            if case["passages"] and not monitor_errors and max(max(observed), memory()[0]) < limit:
                payload = {"language": case["lang"], "microgenres": MICROGENRES,
                           "passages": case["passages"]}
                try:
                    claims = completion(model, PROMPTS["propose"], payload, PROPOSAL_SCHEMA, 40)
                    if claims["labels"] and not monitor_errors and max(max(observed), memory()[0]) < limit:
                        verdicts = completion(model, PROMPTS["judge"], {**payload, **claims}, JUDGE_SCHEMA, 40)
                        received = supported_labels(case["passages"], claims, verdicts)
                    status = "supported" if received else "judge_abstained"
                except (OSError, ValueError, TypeError, KeyError) as error:
                    status = f"annotation_unavailable:{type(error).__name__}"
            elif case["passages"]:
                status = "vram_or_telemetry_pause"
            profiles.append({
                "book_id": case["work_id"], "document_id": case["id"], "title": case["title"],
                "language": case["lang"], "has_reviews": case["reviewed"], "status": status, "labels": received,
                "style_features": features[0] if features else None,
                "style_vector": features[1] if features else None,
            })
            save()
    finally:
        stop.set()
        thread.join(timeout=6)
        save()
    return snapshot()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default="bilingual-pilot")
    args = parser.parse_args()
    run(json.loads(args.sample.read_text(encoding="utf-8-sig")), args.output, args.model)
