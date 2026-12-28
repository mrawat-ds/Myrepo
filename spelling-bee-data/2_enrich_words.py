import argparse
import json
import os
import re
import time
import requests
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel

load_dotenv()

INPUT_PATH = "base_words.json"
OUTPUT_PATH = "words.json"
MW_COLLEGIATE_KEY = os.getenv("MW_COLLEGIATE_KEY", "").strip()
MW_SCHOOL_KEY = os.getenv("MW_SCHOOL_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"

DAILY_MW_LIMIT_PER_KEY = 950
GEMINI_BATCH_SIZE = 30
GEMINI_MIN_INTERVAL = 4.3  # Stay safely under Gemini Free Tier 15 RPM limit
_last_gemini_call = 0.0
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

class GeneratedDetails(BaseModel):
    sentence: str
    clean_origin: str
    fallback_definition: str
    fallback_pos: str

class BatchWordDetails(BaseModel):
    word: str
    sentence: str
    clean_origin: str
    fallback_definition: str
    fallback_pos: str

class BatchGeneratedDetails(BaseModel):
    items: list[BatchWordDetails]

def build_mw_audio_url(audio_code: str) -> str:
    if not audio_code:
        return ""
    if audio_code.startswith("bix"):
        subdir = "bix"
    elif audio_code.startswith("gg"):
        subdir = "gg"
    elif audio_code[0].isdigit() or not audio_code[0].isalpha():
        subdir = "number"
    else:
        subdir = audio_code[0]
    base = "https://media.merriam-webster.com"
    path = f"/audio/prons/en/us/mp3/{subdir}/{audio_code}.mp3"
    return base + path

def fix_mw_audio_url(url: str) -> str:
    if url.startswith("https://merriam-webster.com/audio/"):
        return url.replace("https://merriam-webster.com/audio/", "https://media.merriam-webster.com/audio/", 1)
    return url

def clean_mw_markup(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\{bc\}", "", text)
    text = re.sub(r"\{(?:it|wi|sc|b|inf|sup)\}(.*?)\{/(?:it|wi|sc|b|inf|sup)\}", r"\1", text)
    text = re.sub(r"\{(?:sx|d_link|a_link|et_link)\|([^|\}]+).*?\}", r"\1", text)
    text = re.sub(r"\{.*?\}", "", text)
    return re.sub(r"\s+", " ", text).strip(" :;,")

def fetch_merriam_webster(word: str, use_school: bool = False):
    ref = "sd4" if (use_school and MW_SCHOOL_KEY) else "collegiate"
    key = MW_SCHOOL_KEY if (use_school and MW_SCHOOL_KEY) else MW_COLLEGIATE_KEY
    if not key:
        return None, False

    base = "https://dictionaryapi.com"
    path = f"/api/v3/references/{ref}/json/{requests.utils.quote(word)}?key={key}"
    resp = requests.get(base + path, timeout=10)
    if resp.status_code != 200:
        return None, True

    data = resp.json()
    if not data or not isinstance(data[0], dict):
        return None, True

    entry = data[0]
    defs = entry.get("shortdef", [])
    if not defs:
        return None, True

    hwi = entry.get("hwi", {})
    syllables = hwi.get("hw", word).replace("*", "·")
    audio_code = ""
    for prs in hwi.get("prs", []):
        if "sound" in prs and "audio" in prs["sound"]:
            audio_code = prs["sound"]["audio"]
            break

    raw_et = ""
    if "et" in entry and isinstance(entry["et"], list):
        raw_et = " ".join(part[1] for part in entry["et"] if isinstance(part, list) and part[0] == "text")

    return {
        "partOfSpeech": entry.get("fl", ""),
        "syllables": syllables,
        "definition": defs[0],
        "origin": clean_mw_markup(raw_et),
        "audioUrl": build_mw_audio_url(audio_code),
        "source": f"merriam-webster-{ref}"
    }, True

def fetch_wiktionary(word: str):
    base = "https://dictionaryapi.dev"
    path = f"/api/v2/entries/en/{requests.utils.quote(word)}"
    resp = requests.get(base + path, timeout=10)
    if resp.status_code != 200:
        return None

    data = resp.json()
    if not data or not isinstance(data, list):
        return None

    entry = data[0]
    meanings = entry.get("meanings", [])
    pos = meanings[0].get("partOfSpeech", "") if meanings else ""
    definition = ""
    example = ""
    if meanings and meanings[0].get("definitions"):
        first_def = meanings[0]["definitions"][0]
        definition = first_def.get("definition", "")
        example = first_def.get("example", "")

    audio_url = ""
    for p in entry.get("phonetics", []):
        if p.get("audio"):
            audio_url = p["audio"]
            break

    return {
        "partOfSpeech": pos,
        "syllables": word,
        "definition": definition,
        "origin": entry.get("origin", ""),
        "sentence": example,
        "audioUrl": audio_url,
        "source": "wiktionary"
    }

def _throttle_gemini() -> None:
    global _last_gemini_call
    elapsed = time.monotonic() - _last_gemini_call
    if elapsed < GEMINI_MIN_INTERVAL:
        time.sleep(GEMINI_MIN_INTERVAL - elapsed)
    _last_gemini_call = time.monotonic()

def _retry_delay_for_error(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1)) + 2.0
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+)s", msg)
    if m:
        return float(m.group(1)) + 2.0
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return 30.0
    return float(2 ** (attempt + 1))

def generate_with_gemini(word: str, definition: str, pos: str, raw_origin: str, max_retries: int = 6):
    if not gemini_client:
        return "", raw_origin, definition, pos

    prompt = (
        f"For the English spelling bee word '{word}' ({pos}): "
        f"Known definition: '{definition}'. Known raw etymology: '{raw_origin}'. "
        "Provide: (1) a clear, natural, age-appropriate example sentence using the exact word, "
        "(2) a concise 1-sentence language-of-origin summary (expanding abbreviations like 'L' to 'Latin'; "
        "if the known raw etymology is empty, provide the word's language of origin from your knowledge), "
        "and if the known definition or part of speech was empty, provide an accurate dictionary definition and part of speech."
    )
    for attempt in range(max_retries):
        try:
            _throttle_gemini()
            res = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": GeneratedDetails,
                },
            )
            parsed = json.loads(res.text)
            return (
                parsed.get("sentence", "").strip(),
                parsed.get("clean_origin", "").strip() or raw_origin,
                definition or parsed.get("fallback_definition", "").strip(),
                pos or parsed.get("fallback_pos", "").strip(),
            )
        except Exception as e:
            if attempt < max_retries - 1:
                delay = _retry_delay_for_error(e, attempt)
                print(f"  [Gemini retry for '{word}' in {delay:.1f}s]", flush=True)
                time.sleep(delay)
            else:
                print(f"  [Gemini warning for '{word}']: {e}", flush=True)
    return "", raw_origin, definition, pos

def generate_batch_with_gemini(batch_entries: list[dict], max_retries: int = 6) -> dict[str, dict]:
    """Call Gemini once for a batch of words, returning a map of word.lower() -> generated fields."""
    if not gemini_client or not batch_entries:
        return {}

    payload = [
        {
            "word": e["word"],
            "partOfSpeech": e.get("partOfSpeech", ""),
            "definition": e.get("definition", ""),
            "raw_origin": e.get("origin", ""),
        }
        for e in batch_entries
    ]
    prompt = (
        "For each English spelling bee word in the JSON list below, return an item with the EXACT 'word' string and:\n"
        "1. 'sentence': a clear, natural, age-appropriate example sentence using the exact word.\n"
        "2. 'clean_origin': a concise 1-sentence language-of-origin summary (expanding abbreviations like 'L' to 'Latin' or 'Gk' to 'Greek'; "
        "if 'raw_origin' is empty, provide the word's language of origin from your knowledge).\n"
        "3. 'fallback_definition': if 'definition' is empty, provide an accurate dictionary definition; otherwise return ''.\n"
        "4. 'fallback_pos': if 'partOfSpeech' is empty, provide the part of speech; otherwise return ''.\n\n"
        f"Words:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    out: dict[str, dict] = {}
    for attempt in range(max_retries):
        try:
            _throttle_gemini()
            res = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": BatchGeneratedDetails,
                },
            )
            parsed = json.loads(res.text)
            for item in parsed.get("items", []):
                w = (item.get("word") or "").strip().lower()
                if w:
                    out[w] = item
            break
        except Exception as e:
            if attempt < max_retries - 1:
                delay = _retry_delay_for_error(e, attempt)
                print(f"  [Gemini batch retry ({len(batch_entries)} words) in {delay:.1f}s]", flush=True)
                time.sleep(delay)
            else:
                print(f"  [Gemini batch warning ({len(batch_entries)} words)]: {e}", flush=True)

    # Check if any words were missed or incomplete; retry missed ones together if >1, else single-word
    missing = []
    for e in batch_entries:
        key = e["word"].lower()
        got = out.get(key)
        needs_def = not e.get("definition")
        if not got or not got.get("sentence", "").strip() or (needs_def and not got.get("fallback_definition", "").strip()):
            missing.append(e)

    for e in missing:
        key = e["word"].lower()
        sent, clean_orig, defn, pos = generate_with_gemini(
            e["word"], e.get("definition", ""), e.get("partOfSpeech", ""), e.get("origin", "")
        )
        out[key] = {
            "word": e["word"],
            "sentence": sent,
            "clean_origin": clean_orig,
            "fallback_definition": defn,
            "fallback_pos": pos,
        }
    return out

def save_progress(base_words: list[dict], existing: dict[str, dict]) -> list[dict]:
    final_list = [existing[w["word"].lower()] for w in base_words if w["word"].lower() in existing]
    tmp_path = OUTPUT_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(final_list, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, OUTPUT_PATH)
    return final_list

def print_summary(entries: list[dict]) -> None:
    total = len(entries)
    with_def = sum(1 for x in entries if x.get("definition"))
    with_audio = sum(1 for x in entries if x.get("audioUrl"))
    with_sentence = sum(1 for x in entries if x.get("sentence"))
    print(
        f"Summary -> Total: {total} | With definition: {with_def} | "
        f"With audioUrl: {with_audio} | With sentence: {with_sentence}"
    )

def apply_gemini_result(base_item: dict, info: dict, generated: dict) -> dict:
    definition = info.get("definition", "") or generated.get("fallback_definition", "").strip()
    pos = info.get("partOfSpeech", "") or generated.get("fallback_pos", "").strip()
    sentence = info.get("sentence", "") or generated.get("sentence", "").strip()
    origin = generated.get("clean_origin", "").strip() or info.get("origin", "")
    return {
        **base_item,
        "partOfSpeech": pos,
        "syllables": info.get("syllables", base_item["word"]),
        "definition": definition,
        "origin": origin,
        "sentence": sentence,
        "audioUrl": fix_mw_audio_url(info.get("audioUrl", "")),
        "source": info.get("source", ""),
    }

def main():
    parser = argparse.ArgumentParser(description="Enrich spelling bee words with M-W, Wiktionary, and Gemini.")
    parser.add_argument(
        "--backfill-only",
        action="store_true",
        help="Only backfill incomplete entries already in words.json using Gemini (skip fetching new words from M-W).",
    )
    parser.add_argument(
        "--continue-new",
        action="store_true",
        help="After backfilling existing incomplete entries, continue fetching new words from M-W in the same run.",
    )
    args = parser.parse_args()

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        base_words = json.load(f)

    base_by_key = {item["word"].lower(): item for item in base_words}

    existing = {}
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                item["audioUrl"] = fix_mw_audio_url(item.get("audioUrl", ""))
                existing[item["word"].lower()] = item

    # Phase 1: Backfill any entry already in words.json that is missing sentence or definition,
    # skipping Merriam-Webster and Wiktionary completely and calling only Gemini.
    to_backfill = []
    for item in base_words:
        key = item["word"].lower()
        prev = existing.get(key)
        if not prev:
            continue
        if prev.get("definition") and prev.get("sentence"):
            continue
        to_backfill.append(prev)

    if to_backfill:
        print(
            f"Backfilling {len(to_backfill)} existing entries with {GEMINI_MODEL} "
            f"(skipping Merriam-Webster/Wiktionary)...",
            flush=True,
        )
        batches = [
            to_backfill[i : i + GEMINI_BATCH_SIZE]
            for i in range(0, len(to_backfill), GEMINI_BATCH_SIZE)
        ]
        completed_words = 0
        for idx, batch in enumerate(batches, 1):
            generated_map = generate_batch_with_gemini(batch)
            for prev in batch:
                key = prev["word"].lower()
                gen = generated_map.get(key, {})
                existing[key] = apply_gemini_result(base_by_key[key], prev, gen)
            completed_words += len(batch)
            save_progress(base_words, existing)
            if idx % 5 == 0 or idx == len(batches):
                print(
                    f"  Backfilled {completed_words}/{len(to_backfill)} existing words "
                    f"({idx}/{len(batches)} batches)...",
                    flush=True,
                )

        final_list = save_progress(base_words, existing)
        print(f"Backfill complete. Saved {len(final_list)} enriched words to {OUTPUT_PATH}.", flush=True)
        print_summary(final_list)
        if not args.continue_new:
            return

    if args.backfill_only:
        final_list = save_progress(base_words, existing)
        print(f"Saved {len(final_list)} enriched words to {OUTPUT_PATH}.")
        print_summary(final_list)
        return

    # Phase 2: Fetch new words (not yet in words.json) from Merriam-Webster / Wiktionary + Gemini.
    collegiate_calls = 0
    school_calls = 0
    processed_new = 0

    for item in base_words:
        key = item["word"].lower()
        if key in existing and existing[key].get("definition") and existing[key].get("sentence"):
            continue

        if key in existing:
            info = existing[key]
        else:
            use_school = bool(MW_SCHOOL_KEY) and school_calls < DAILY_MW_LIMIT_PER_KEY
            if not use_school and MW_COLLEGIATE_KEY and collegiate_calls >= DAILY_MW_LIMIT_PER_KEY:
                print(f"\nReached daily Merriam-Webster limit. Progress saved to {OUTPUT_PATH}. Run again tomorrow to continue!")
                break

            info, called_mw = fetch_merriam_webster(item["word"], use_school=use_school)
            if called_mw:
                if use_school:
                    school_calls += 1
                else:
                    collegiate_calls += 1

            if not info:
                info = fetch_wiktionary(item["word"]) or {
                    "partOfSpeech": "",
                    "syllables": item["word"],
                    "definition": "",
                    "origin": "",
                    "sentence": "",
                    "audioUrl": "",
                    "source": "gemini-fallback",
                }

        sentence = info.get("sentence", "")
        origin = info.get("origin", "")
        definition = info.get("definition", "")
        pos = info.get("partOfSpeech", "")

        if not sentence or not definition or origin:
            gen_sent, clean_orig, definition, pos = generate_with_gemini(item["word"], definition, pos, origin)
            sentence = sentence or gen_sent
            origin = clean_orig or origin

        enriched = {
            **item,
            "partOfSpeech": pos,
            "syllables": info.get("syllables", item["word"]),
            "definition": definition,
            "origin": origin,
            "sentence": sentence,
            "audioUrl": fix_mw_audio_url(info.get("audioUrl", "")),
            "source": info.get("source", ""),
        }
        existing[key] = enriched
        processed_new += 1

        if processed_new % 10 == 0:
            final_list = save_progress(base_words, existing)
            print(f"Processed {len(final_list)}/{len(base_words)} words (M-W Collegiate: {collegiate_calls}, School: {school_calls})...")

        time.sleep(0.15)

    final_list = save_progress(base_words, existing)
    print(f"Saved {len(final_list)} enriched words to {OUTPUT_PATH}.")
    print_summary(final_list)

if __name__ == "__main__":
    main()
