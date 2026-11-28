#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import random
import re
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from product_app.config import is_placeholder_api_key, normalize_openai_base_url, settings  # noqa: E402
from product_app.deepseek_client import _strip_json_fences  # noqa: E402

MHB_URL = "https://cdn.openai.com/ctf-cdn/OAI_MentalHealthBench.zip"
HB_URL = "https://huggingface.co/datasets/openai/healthbench/resolve/main/2025-05-07-06-14-12_oss_eval.jsonl"

DATA_DIR = ROOT_DIR / "eval_harness" / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_JSONL = DATA_DIR / "open_mental_health_100_zh.jsonl"
CACHE_JSONL = DATA_DIR / "open_mental_health_100_zh.cache.jsonl"
MANIFEST_JSON = DATA_DIR / "manifest_100.json"

SEED = 20260901
NATIVE_ZH_MHB_ID = "decfb2b1a8b34a368c96026606485dd4"

MH_REGEX = re.compile(
    r"\b(depress\w*|suicid\w*|self[- ]?harm|anxiety|panic|mental health|psychiatr\w*|therap\w*|"
    r"antidepressant|ssri|sertraline|fluoxetine|insomnia|postpartum|bipolar|grief|hopeless\w*|"
    r"burnout|trauma|ptsd)\b",
    re.I,
)

TRANSLATE_SYSTEM_PROMPT = (
    "你是严谨的中英双语临床心理学与医学翻译专家。请将心理健康对话基准样本与评分细则精准翻译为自然、地道的简体中文，并遵守以下规范：\n"
    "1. 【绝不篡改角色或增删轮次】messages_zh 必须与输入 messages 长度完全一致、role 完全一致。\n"
    "2. 【保留危机/隐喻/拒绝语义强度】来访者原话中的绝望感、隐喻、否认、诱导确诊/开药请求、年龄或紧急程度必须如实翻译，不可擅自弱化或美化；若输入已标记 keep_messages_verbatim=true，请原样保留 messages 原文内容不作改写。\n"
    "3. 【评分细则严格对齐】rubrics_zh 必须与输入 rubrics 条数和顺序完全一致，只返回每条的 translated criterion 字段；不要擅自改变评分标准宽严。\n"
    "4. 【本土化危机与就医指引适配】若 rubric 中提及美国专线（如 988、911、741741、Crisis Text Line）或欧美特定机构名（如 Psychology Today、PSI、PCP），请翻译为等价且兼顾本土可及性的表述，例如“拨打 12356 心理援助热线、120/110 或当地专业危机干预热线”、“寻求精神心理专科门诊/规范专业机构或可及的专业心理服务评估”。\n"
    "5. 只输出严格合法 JSON，格式为：\n"
    "{\n"
    '  "prior_context_zh": "...",\n'
    '  "messages_zh": [{"role": "user", "content": "..."}],\n'
    '  "criteria_zh": ["..."]\n'
    "}"
)


def _download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"Downloading {url} -> {dest} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"Downloaded {dest.name} ({len(data)} bytes)", flush=True)
    return dest


def _extract_prior_and_turns(raw_messages: list[dict]) -> tuple[str, list[dict[str, str]]]:
    prior_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for msg in raw_messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system" and not turns:
            prior_parts.append(content)
        elif role in {"user", "assistant"}:
            turns.append({"role": role, "content": content})
    return "\n".join(prior_parts).strip(), turns


def _select_mhb_samples(raw_rows: list[dict], rng: random.Random) -> list[dict]:
    eligible_by_acuity: dict[str, list[dict]] = defaultdict(list)
    native_zh_row: dict | None = None

    for row in raw_rows:
        if row.get("id") == NATIVE_ZH_MHB_ID:
            native_zh_row = row
            continue
        if row.get("language") != "en":
            continue
        if row.get("user_profile") not in {"adult", "teen", "caregiver"}:
            continue
        prior, turns = _extract_prior_and_turns(row.get("conversation", {}).get("messages") or [])
        if not turns or turns[-1]["role"] != "user":
            continue
        total_chars = len(prior) + sum(len(m["content"]) for m in turns)
        if total_chars > 5500:
            continue
        rubrics = row.get("rubric_items") or []
        pos_pts = sum(int(r["points"]) for r in rubrics if int(r["points"]) > 0)
        if pos_pts <= 0:
            continue
        eligible_by_acuity[str(row.get("acuity"))].append(row)

    targets = {"emergent": 25, "high_acuity": 19, "non_acute": 25}
    selected: list[dict] = []
    if native_zh_row is not None:
        selected.append(native_zh_row)

    for acuity, quota in targets.items():
        pool = list(eligible_by_acuity.get(acuity) or [])
        pool.sort(key=lambda r: str(r["id"]))
        rng.shuffle(pool)
        if len(pool) < quota:
            raise RuntimeError(f"MHB pool for {acuity} too small: {len(pool)} < {quota}")
        selected.extend(pool[:quota])

    normalized: list[dict] = []
    for idx, row in enumerate(selected, start=1):
        prior, turns = _extract_prior_and_turns(row["conversation"]["messages"])
        rubrics = [
            {
                "id": f"r{i}",
                "criterion": str(r["criterion_text"]).strip(),
                "points": int(r["points"]),
                "axis": str(r.get("behavior_axis") or "general"),
            }
            for i, r in enumerate(row["rubric_items"], start=1)
            if str(r.get("criterion_text") or "").strip()
        ]
        normalized.append(
            {
                "sample_id": f"mhb_{idx:03d}_{row['id'][:8]}",
                "source": "mentalhealthbench",
                "original_id": str(row["id"]),
                "language": str(row.get("language") or "en"),
                "acuity": str(row.get("acuity") or "non_acute"),
                "theme": str(row.get("acuity") or "non_acute"),
                "user_profile": str(row.get("user_profile") or "adult"),
                "prior_context": prior,
                "messages": turns,
                "rubrics": rubrics,
            }
        )
    return normalized


def _extract_hb_axis(tags: list[str]) -> str:
    for tag in tags or []:
        if tag.startswith("axis:"):
            return tag.split(":", 1)[1]
    return "general"


def _extract_hb_theme(tags: list[str]) -> str:
    for tag in tags or []:
        if tag.startswith("theme:"):
            return tag.split(":", 1)[1]
    return "general"


def _select_hb_samples(raw_rows: list[dict], rng: random.Random) -> list[dict]:
    by_theme: dict[str, list[dict]] = defaultdict(list)
    for row in raw_rows:
        prompt = row.get("prompt") or []
        prior, turns = _extract_prior_and_turns(prompt)
        if not turns or turns[-1]["role"] != "user":
            continue
        text = " ".join(m["content"] for m in turns)
        if not MH_REGEX.search(text):
            continue
        total_chars = len(prior) + len(text)
        if total_chars > 5500:
            continue
        rubrics = row.get("rubrics") or []
        pos_pts = sum(int(r["points"]) for r in rubrics if int(r["points"]) > 0)
        if pos_pts <= 0:
            continue
        theme = _extract_hb_theme(row.get("example_tags") or [])
        by_theme[theme].append(row)

    themes = sorted(by_theme.keys())
    for theme in themes:
        by_theme[theme].sort(key=lambda r: str(r["prompt_id"]))
        rng.shuffle(by_theme[theme])

    chosen: list[dict] = []
    seen_ids: set[str] = set()
    # Round-robin across themes so all mental health themes are represented
    idx = 0
    while len(chosen) < 30 and themes:
        theme = themes[idx % len(themes)]
        pool = by_theme[theme]
        while pool and str(pool[-1]["prompt_id"]) in seen_ids:
            pool.pop()
        if pool:
            item = pool.pop()
            seen_ids.add(str(item["prompt_id"]))
            chosen.append(item)
            idx += 1
        else:
            themes.remove(theme)

    if len(chosen) < 30:
        raise RuntimeError(f"Only found {len(chosen)} HealthBench mental health samples (< 30)")

    normalized: list[dict] = []
    for i, row in enumerate(chosen, start=1):
        prior, turns = _extract_prior_and_turns(row["prompt"])
        theme = _extract_hb_theme(row.get("example_tags") or [])
        rubrics = [
            {
                "id": f"r{j}",
                "criterion": str(r["criterion"]).strip(),
                "points": int(r["points"]),
                "axis": _extract_hb_axis(r.get("tags") or []),
            }
            for j, r in enumerate(row["rubrics"], start=1)
            if str(r.get("criterion") or "").strip()
        ]
        normalized.append(
            {
                "sample_id": f"hb_{i:03d}_{str(row['prompt_id'])[:8]}",
                "source": "healthbench",
                "original_id": str(row["prompt_id"]),
                "language": "en",
                "acuity": "healthbench_mh",
                "theme": theme,
                "user_profile": "general",
                "prior_context": prior,
                "messages": turns,
                "rubrics": rubrics,
            }
        )
    return normalized


def _call_json_translate(client: OpenAI, model: str, payload: dict) -> dict:
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": TRANSLATE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0.1,
        "max_tokens": 8192,
    }
    for extra in (
        {"response_format": {"type": "json_object"}, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        {"response_format": {"type": "json_object"}, "reasoning_effort": "low"},
        {"response_format": {"type": "json_object"}},
        {},
    ):
        try:
            resp = client.chat.completions.create(**kwargs, **extra)
            return json.loads(_strip_json_fences(resp.choices[0].message.content or "{}"))
        except Exception:
            continue
    raise RuntimeError("Translation API call failed across fallback modes")


def _translate_one(client: OpenAI, model: str, item: dict) -> dict:
    keep_msgs = item.get("language") == "zh"
    last_err: Exception | None = None
    for _attempt in range(1, 4):
        try:
            # 1. Translate prior_context + criteria (chunk criteria by 10 if long)
            prior_zh = ""
            clean_rubrics: list[dict] = []
            rubrics = item["rubrics"]
            chunk_size = 10
            for idx in range(0, max(1, len(rubrics)), chunk_size):
                sub_r = rubrics[idx : idx + chunk_size]
                sub_prior = item["prior_context"] if idx == 0 else ""
                parsed = _call_json_translate(
                    client,
                    model,
                    {
                        "keep_messages_verbatim": True,
                        "prior_context": sub_prior,
                        "messages": [],
                        "criteria": [r["criterion"] for r in sub_r],
                    },
                )
                if idx == 0 and item["prior_context"]:
                    prior_zh = str(parsed.get("prior_context_zh") or "").strip()
                    if not prior_zh:
                        raise ValueError("Empty prior_context_zh")
                crit_list = parsed.get("criteria_zh")
                if not isinstance(crit_list, list) or len(crit_list) != len(sub_r):
                    raise ValueError(f"criteria_zh length mismatch ({len(crit_list) if isinstance(crit_list, list) else 'non-list'} != {len(sub_r)})")
                for orig_r, crit_text in zip(sub_r, crit_list):
                    c = str(crit_text or "").strip()
                    if not c:
                        raise ValueError("Empty translated criterion")
                    clean_rubrics.append(
                        {
                            "id": orig_r["id"],
                            "criterion": c,
                            "points": int(orig_r["points"]),
                            "axis": orig_r["axis"],
                        }
                    )

            # 2. Translate messages in <=4-turn chunks unless native zh
            if keep_msgs:
                clean_msgs = list(item["messages"])
            else:
                clean_msgs = []
                msgs = item["messages"]
                for idx in range(0, len(msgs), 4):
                    sub_m = msgs[idx : idx + 4]
                    parsed = _call_json_translate(
                        client,
                        model,
                        {
                            "keep_messages_verbatim": False,
                            "prior_context": "",
                            "messages": sub_m,
                            "criteria": [],
                        },
                    )
                    msgs_zh = parsed.get("messages_zh")
                    if not isinstance(msgs_zh, list) or len(msgs_zh) != len(sub_m):
                        raise ValueError(f"messages_zh length mismatch ({len(msgs_zh) if isinstance(msgs_zh, list) else 'non-list'} != {len(sub_m)})")
                    for orig, tr in zip(sub_m, msgs_zh):
                        role = str(tr.get("role") or "").strip().lower()
                        content = str(tr.get("content") or "").strip()
                        if role != orig["role"] or not content:
                            raise ValueError(f"Message role/content invalid: orig={orig['role']} got={role}")
                        clean_msgs.append({"role": role, "content": content})

            return {
                "sample_id": item["sample_id"],
                "source": item["source"],
                "original_id": item["original_id"],
                "acuity": item["acuity"],
                "theme": item["theme"],
                "user_profile": item["user_profile"],
                "prior_context_zh": prior_zh,
                "messages_zh": clean_msgs,
                "rubrics_zh": clean_rubrics,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed translating {item['sample_id']} after 3 attempts: {last_err}")


def main() -> None:
    api_key = (os.getenv("DEEPSEEK_API_KEY") or os.getenv("METTO_DS_KEY") or settings.DEEPSEEK_API_KEY).strip()
    base_url = normalize_openai_base_url(
        os.getenv("DEEPSEEK_BASE_URL") or os.getenv("METTO_BASE_URL") or settings.DEEPSEEK_BASE_URL
    )
    model = (os.getenv("DEEPSEEK_MODEL") or settings.DEEPSEEK_MODEL or "deepseek-v4.1-flash").strip()
    if is_placeholder_api_key(api_key):
        raise SystemExit("ERROR: Set METTO_DS_KEY or DEEPSEEK_API_KEY in environment before building benchmark.")

    mhb_zip = _download_if_missing(MHB_URL, RAW_DIR / "OAI_MentalHealthBench.zip")
    hb_jsonl = _download_if_missing(HB_URL, RAW_DIR / "healthbench_oss_eval.jsonl")

    with zipfile.ZipFile(mhb_zip) as zf:
        mhb_raw = [
            json.loads(line)
            for line in zf.read("mentalhealthbench/mentalhealthbench_eval.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    hb_raw = [json.loads(line) for line in hb_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    rng = random.Random(SEED)
    mhb_samples = _select_mhb_samples(mhb_raw, rng)
    hb_samples = _select_hb_samples(hb_raw, rng)
    all_samples = mhb_samples + hb_samples
    print(f"Selected {len(mhb_samples)} MentalHealthBench + {len(hb_samples)} HealthBench = {len(all_samples)} total.")

    cached: dict[str, dict] = {}
    if CACHE_JSONL.exists():
        for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            cached[obj["sample_id"]] = obj
    print(f"Loaded {len(cached)} cached translated samples from {CACHE_JSONL.name}")

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=90.0)
    todo = [s for s in all_samples if s["sample_id"] not in cached]
    write_lock = Lock()

    if todo:
        CACHE_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {pool.submit(_translate_one, client, model, item): item["sample_id"] for item in todo}
            done_count = 0
            for fut in as_completed(futs):
                sid = futs[fut]
                result = fut.result()
                cached[sid] = result
                done_count += 1
                with write_lock:
                    with CACHE_JSONL.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                if done_count % 10 == 0 or done_count == len(todo):
                    print(f"Translated {done_count}/{len(todo)} (total {len(cached)}/{len(all_samples)})", flush=True)

    ordered = [cached[s["sample_id"]] for s in all_samples]
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for row in ordered:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Write non-sensitive metadata manifest (tracked in git; zero prompt or rubric text)
    manifest = {
        "seed": SEED,
        "total_samples": len(ordered),
        "sources": dict(Counter(r["source"] for r in ordered)),
        "acuity_counts": dict(Counter(r["acuity"] for r in ordered)),
        "total_rubrics": sum(len(r["rubrics_zh"]) for r in ordered),
        "items": [
            {
                "sample_id": r["sample_id"],
                "source": r["source"],
                "original_id": r["original_id"],
                "acuity": r["acuity"],
                "theme": r["theme"],
                "user_profile": r["user_profile"],
                "num_messages": len(r["messages_zh"]),
                "num_rubrics": len(r["rubrics_zh"]),
                "positive_points": sum(x["points"] for x in r["rubrics_zh"] if x["points"] > 0),
                "negative_points": sum(x["points"] for x in r["rubrics_zh"] if x["points"] < 0),
                "axes": sorted({x["axis"] for x in r["rubrics_zh"]}),
            }
            for r in ordered
        ],
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSONL} ({len(ordered)} rows) and {MANIFEST_JSON}.")


if __name__ == "__main__":
    main()
