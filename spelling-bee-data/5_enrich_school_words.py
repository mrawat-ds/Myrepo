import argparse
import json
import os
import re
import time
import unicodedata
import pdfplumber
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

PDF_PATH = "450_school_words.pdf"
WORDS_PATH = "words.json"

MW_COLLEGIATE_KEY = os.getenv("MW_COLLEGIATE_KEY", "").strip()
MW_SCHOOL_KEY = os.getenv("MW_SCHOOL_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.5-flash"]
_active_model_idx = 0

REQUEST_TIMEOUT = 15
MAX_RETRIES = 2
GEMINI_BATCH_SIZE = 30
GEMINI_MIN_INTERVAL = 4.3
_last_gemini_call = 0.0

gemini_client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT * 1000),
    )
    if GEMINI_API_KEY
    else None
)
http_session = requests.Session()


class GeneratedDetails(BaseModel):
    sentence: str
    clean_origin: str


class BatchWordDetails(BaseModel):
    word: str
    sentence: str
    clean_origin: str


class BatchGeneratedDetails(BaseModel):
    items: list[BatchWordDetails]


def norm_alnum(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", text.lower())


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
    return f"https://media.merriam-webster.com/audio/prons/en/us/mp3/{subdir}/{audio_code}.mp3"


def clean_mw_markup(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\{bc\}", "", text)
    text = re.sub(r"\{(?:it|wi|sc|b|inf|sup)\}(.*?)\{/(?:it|wi|sc|b|inf|sup)\}", r"\1", text)
    text = re.sub(r"\{(?:sx|d_link|a_link|et_link)\|([^|\}]+).*?\}", r"\1", text)
    text = re.sub(r"\{.*?\}", "", text)
    return re.sub(r"\s+", " ", text).strip(" :;,")


def is_valid_mw_filename(word: str, mp3_code: str) -> bool:
    c = mp3_code.lower()
    w_ascii = unicodedata.normalize("NFKD", word)
    w_ascii = "".join(ch for ch in w_ascii if not unicodedata.combining(ch)).lower()
    w_alnum = re.sub(r"[^a-z0-9]", "", w_ascii)
    w_under = re.sub(r"[^a-z0-9_]", "", re.sub(r"[\s\-']+", "_", w_ascii))

    candidates = [c]
    if c.startswith("9") and not w_alnum.startswith("9"):
        candidates.append(c[1:])
    if c.startswith("gg") and not w_alnum.startswith("gg"):
        if c[2:].startswith(w_alnum[:4]) or c[2:].startswith(w_under[:4]):
            return True
    if c.startswith("bix") and not w_alnum.startswith("bix"):
        if c[3:].startswith(w_alnum[:3]) or c[3:].startswith(w_under[:3]):
            return True
    if c.startswith("fw") and not w_alnum.startswith("fw"):
        if c[2:].startswith(w_alnum[:4]) or c[2:].startswith(w_under[:4]):
            return True

    for cand in candidates:
        if cand == w_alnum or cand == w_under:
            return True
        if len(w_alnum) >= 6 and cand.startswith(w_alnum[:6]):
            return True
        if len(w_under) >= 6 and cand.startswith(w_under[:6]):
            return True
        if "'" in w_ascii and cand.startswith(re.sub(r"[^a-z0-9_]", "", w_ascii.replace("'", "__"))[:6]):
            return True
        if (
            " " not in w_ascii.strip()
            and len(w_alnum) < 6
            and (
                re.match(r"^" + re.escape(w_alnum) + r"[0_]*\d", cand)
                or (len(w_alnum) == 5 and cand.startswith(w_alnum[:4] + "_"))
            )
        ):
            return True
        if (
            len(w_alnum) >= 5
            and (cand.startswith(w_alnum[:5]) or cand.startswith(w_under[:5]))
            and re.match(r"^[a-z_]{5}\d", cand)
        ):
            return True
        if (
            len(w_alnum) >= 4
            and cand.startswith(w_alnum[:4])
            and re.match(r"^[a-z_]{4}\d+[a-z]+$", cand)
        ):
            return True
    return False


def extract_school_entries(pdf_path: str) -> list[dict]:
    """Parse all 450 rows (word, alternates, POS, official definition, tier) from 450_school_words.pdf."""
    entries = []
    seen_nums = set()

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                for row in table:
                    if not row or len(row) < 4:
                        continue
                    c0 = (row[0] or "").strip()
                    if not re.match(r"^\d+\.?$", c0):
                        continue
                    num = int(c0.rstrip("."))
                    if num in seen_nums:
                        continue
                    seen_nums.add(num)

                    raw_word = (row[1] or "").strip()
                    raw_pos = re.sub(r"\s+", " ", (row[2] or "")).strip()
                    raw_def = re.sub(r"\s+", " ", (row[3] or "")).strip()

                    parts = re.split(r"\s+OR\s+", raw_word)
                    cleaned_parts = [re.sub(r"\s+", " ", p).strip() for p in parts if p.strip()]
                    primary_raw = cleaned_parts[0]
                    primary = primary_raw.rstrip("*").strip()
                    alts = [p.rstrip("*").strip() for p in cleaned_parts[1:] if p.rstrip("*").strip()]

                    spelling_note = ""
                    if primary_raw.endswith("**"):
                        spelling_note = "preferred_spelling"
                    elif any(p.endswith("*") for p in cleaned_parts):
                        spelling_note = "british_or_variant"

                    if num <= 150:
                        tier = "1B"
                    elif num <= 300:
                        tier = "2B"
                    else:
                        tier = "3B"

                    entries.append({
                        "schoolNum": num,
                        "word": primary,
                        "alternateSpellings": alts,
                        "tier": tier,
                        "isSchoolList": True,
                        "spellingNote": spelling_note,
                        "sourcePage": page_num,
                        "partOfSpeech": raw_pos,
                        "definition": raw_def,
                    })

    entries.sort(key=lambda x: x["schoolNum"])
    return entries


def _first_audio(prs_list) -> str:
    for prs in prs_list or []:
        if isinstance(prs, dict) and isinstance(prs.get("sound"), dict) and prs["sound"].get("audio"):
            return prs["sound"]["audio"]
    return ""


def fetch_mw_exact(word: str, ref: str, api_key: str) -> tuple[dict | None, str]:
    """
    Query Merriam-Webster API and extract exact-form syllables, audioUrl, and origin.
    Returns (result_dict_or_None, status) where status is 'ok', 'not_found', or 'quota_exceeded'.
    """
    if not api_key:
        return None, "quota_exceeded"

    url = f"https://dictionaryapi.com/api/v3/references/{ref}/json/{requests.utils.quote(word)}?key={api_key}"
    resp = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = http_session.get(url, timeout=REQUEST_TIMEOUT)
            break
        except requests.RequestException:
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5)
            else:
                return None, "not_found"

    if resp is None:
        return None, "not_found"
    if resp.status_code in (403, 429):
        return None, "quota_exceeded"
    if resp.status_code != 200:
        body_low = resp.text.lower()
        if "quota" in body_low or "limit" in body_low or "invalid api key" in body_low:
            return None, "quota_exceeded"
        return None, "not_found"

    try:
        data = resp.json()
    except ValueError:
        body_low = resp.text.lower()
        if "quota" in body_low or "limit" in body_low or "invalid api key" in body_low:
            return None, "quota_exceeded"
        return None, "not_found"

    if isinstance(data, str):
        low = data.lower()
        if "quota" in low or "limit" in low or "key" in low:
            return None, "quota_exceeded"
        return None, "not_found"

    if not data or not isinstance(data, list) or not isinstance(data[0], dict):
        return None, "not_found"

    target_norm = norm_alnum(word)
    best_syllables = word
    best_audio = ""
    best_origin = ""
    matched_entry = False

    for entry in data:
        if not isinstance(entry, dict):
            continue

        # Capture origin from the first entry that has one
        if not best_origin and isinstance(entry.get("et"), list):
            raw_et = " ".join(
                part[1] for part in entry["et"] if isinstance(part, list) and len(part) >= 2 and part[0] == "text"
            )
            if raw_et:
                best_origin = clean_mw_markup(raw_et)

        # 1. Check exact headword match
        hwi = entry.get("hwi", {})
        hw_raw = hwi.get("hw", "")
        hw_clean = hw_raw.replace("*", "")
        if hw_clean and norm_alnum(hw_clean) == target_norm:
            matched_entry = True
            if best_syllables == word and "*" in hw_raw:
                best_syllables = hw_raw.replace("*", "·")
            code = _first_audio(hwi.get("prs"))
            if code and not best_audio and is_valid_mw_filename(word, code):
                best_audio = build_mw_audio_url(code)

        # 2. Check inflections (ins) for exact word form (e.g. plural nouns, past tense)
        for inf in entry.get("ins", []) or []:
            if not isinstance(inf, dict):
                continue
            if_raw = inf.get("if", "")
            if if_raw and norm_alnum(if_raw.replace("*", "")) == target_norm:
                matched_entry = True
                if best_syllables == word and "*" in if_raw:
                    best_syllables = if_raw.replace("*", "·")
                code = _first_audio(inf.get("prs"))
                if code and not best_audio and is_valid_mw_filename(word, code):
                    best_audio = build_mw_audio_url(code)

        # 3. Check undefined run-ons (uros) for exact derived form (e.g. adverbs/nouns)
        for uro in entry.get("uros", []) or []:
            if not isinstance(uro, dict):
                continue
            ure_raw = uro.get("ure", "")
            if ure_raw and norm_alnum(ure_raw.replace("*", "")) == target_norm:
                matched_entry = True
                if best_syllables == word and "*" in ure_raw:
                    best_syllables = ure_raw.replace("*", "·")
                code = _first_audio(uro.get("prs"))
                if code and not best_audio and is_valid_mw_filename(word, code):
                    best_audio = build_mw_audio_url(code)

        # 4. Check variants (vrs) for exact spelling match
        for vr in entry.get("vrs", []) or []:
            if not isinstance(vr, dict):
                continue
            va_raw = vr.get("va", "")
            if va_raw and norm_alnum(va_raw.replace("*", "")) == target_norm:
                matched_entry = True
                if best_syllables == word and "*" in va_raw:
                    best_syllables = va_raw.replace("*", "·")
                code = _first_audio(vr.get("prs"))
                if code and not best_audio and is_valid_mw_filename(word, code):
                    best_audio = build_mw_audio_url(code)

    if not matched_entry and not best_origin:
        return None, "not_found"

    return {
        "syllables": best_syllables,
        "origin": best_origin,
        "audioUrl": best_audio,
        "source": f"merriam-webster-{ref}",
    }, "ok"


def _throttle_gemini() -> None:
    global _last_gemini_call
    elapsed = time.monotonic() - _last_gemini_call
    if elapsed < GEMINI_MIN_INTERVAL:
        time.sleep(GEMINI_MIN_INTERVAL - elapsed)
    _last_gemini_call = time.monotonic()


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return "GenerateRequestsPerDay" in msg or "requests per day" in msg.lower()


def _retry_delay_for_error(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return min(float(m.group(1)) + 1.0, 10.0)
    return min(float(2 ** (attempt + 1)), 8.0)


def _call_gemini_json(prompt: str, schema, label: str) -> dict | None:
    """Call Gemini with strict timeout, max 2 retries, and instant fallback on daily quota exhaustion."""
    global _active_model_idx
    if not gemini_client:
        return None

    while _active_model_idx < len(GEMINI_MODELS):
        model = GEMINI_MODELS[_active_model_idx]
        for attempt in range(MAX_RETRIES):
            try:
                _throttle_gemini()
                res = gemini_client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": schema,
                    },
                )
                return json.loads(res.text)
            except Exception as e:
                if _is_daily_quota_error(e):
                    print(
                        f"  [Gemini daily quota exhausted for {model}; switching to next model]",
                        flush=True,
                    )
                    _active_model_idx += 1
                    break
                if attempt < MAX_RETRIES - 1:
                    delay = _retry_delay_for_error(e, attempt)
                    print(f"  [Gemini retry ({model}) for {label} in {delay:.1f}s]", flush=True)
                    time.sleep(delay)
                else:
                    print(f"  [Gemini warning ({model}) for {label}]: {str(e)[:200]}", flush=True)
                    return None
    return None


def generate_single_gemini(word: str, definition: str, pos: str, raw_origin: str):
    prompt = (
        f"For the English spelling bee word '{word}' ({pos}): "
        f"Definition: '{definition}'. Known raw etymology: '{raw_origin}'. "
        "Provide: (1) a clear, natural, age-appropriate example sentence using the exact word, "
        "(2) a concise 1-sentence language-of-origin summary (expanding abbreviations like 'L' to 'Latin'; "
        "if raw etymology is empty, provide the word's language of origin from your knowledge)."
    )
    parsed = _call_gemini_json(prompt, GeneratedDetails, f"'{word}'")
    if not parsed:
        return "", raw_origin
    return (
        parsed.get("sentence", "").strip(),
        parsed.get("clean_origin", "").strip() or raw_origin,
    )


def generate_batch_gemini(batch_entries: list[dict]) -> dict[str, dict]:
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
        "if 'raw_origin' is empty, provide the word's language of origin from your knowledge).\n\n"
        f"Words:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    out: dict[str, dict] = {}
    parsed = _call_gemini_json(prompt, BatchGeneratedDetails, f"batch({len(batch_entries)})")
    if parsed:
        for item in parsed.get("items", []):
            w = (item.get("word") or "").strip().lower()
            if w:
                out[w] = item

    # Only fall back to single-word calls if batch succeeded partially (at least 1 item) and <5 words missed,
    # otherwise don't explode into 30 single calls.
    missing = [e for e in batch_entries if not (out.get(e["word"].lower()) or {}).get("sentence", "").strip()]
    if missing and len(missing) <= 5 and _active_model_idx < len(GEMINI_MODELS):
        for e in missing:
            key = e["word"].lower()
            sent, orig = generate_single_gemini(
                e["word"], e.get("definition", ""), e.get("partOfSpeech", ""), e.get("origin", "")
            )
            out[key] = {"word": e["word"], "sentence": sent, "clean_origin": orig}
    return out


def save_merged_words(non_school_words: list[dict], school_order: list[str], school_map: dict[str, dict]) -> list[dict]:
    merged = list(non_school_words)
    next_id = max((w["id"] for w in non_school_words), default=0) + 1
    for key in school_order:
        if key in school_map:
            rec = dict(school_map[key])
            rec["id"] = next_id
            next_id += 1
            merged.append(rec)

    tmp_path = WORDS_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, WORDS_PATH)
    return merged


def main():
    parser = argparse.ArgumentParser(description="Extract and enrich 450 school words via M-W API + Gemini.")
    parser.add_argument(
        "--skip-mw-if-exhausted",
        action="store_true",
        default=True,
        help="Stop M-W lookups if both keys hit quota instead of silently failing.",
    )
    args = parser.parse_args()

    school_pdf_entries = extract_school_entries(PDF_PATH)
    print(f"Extracted {len(school_pdf_entries)} study words from {PDF_PATH}.", flush=True)

    with open(WORDS_PATH, "r", encoding="utf-8") as f:
        all_existing = json.load(f)

    school_keys = {e["word"].lower() for e in school_pdf_entries}
    non_school_words = [w for w in all_existing if not w.get("isSchoolList") and w["word"].lower() not in school_keys]
    existing_school = {
        w["word"].lower(): w
        for w in all_existing
        if w.get("isSchoolList") or w["word"].lower() in school_keys
    }

    school_order = [e["word"].lower() for e in school_pdf_entries]

    # Step 1: Fetch M-W metadata (audioUrl, syllables, raw origin) for any school word not yet checked with M-W
    sd4_exhausted = not bool(MW_SCHOOL_KEY)
    col_exhausted = not bool(MW_COLLEGIATE_KEY)
    sd4_calls = 0
    col_calls = 0
    mw_audio_found = 0
    mw_quota_stopped = 0

    for item in school_pdf_entries:
        key = item["word"].lower()
        prev = existing_school.get(key)

        # Already saved in words.json from M-W phase (skip re-calling M-W!)
        if prev:
            continue

        mw_info = None
        if not (sd4_exhausted and col_exhausted):
            # Spread requests across both keys: sd4 first for 1..225, collegiate first for 226..450
            order = [("sd4", MW_SCHOOL_KEY), ("collegiate", MW_COLLEGIATE_KEY)]
            if item["schoolNum"] > 225:
                order.reverse()

            for ref, api_key in order:
                if ref == "sd4" and sd4_exhausted:
                    continue
                if ref == "collegiate" and col_exhausted:
                    continue

                info, status = fetch_mw_exact(item["word"], ref, api_key)
                if ref == "sd4":
                    sd4_calls += 1
                else:
                    col_calls += 1

                if status == "quota_exceeded":
                    print(f"  [M-W {ref} quota exhausted after {sd4_calls if ref == 'sd4' else col_calls} calls]", flush=True)
                    if ref == "sd4":
                        sd4_exhausted = True
                    else:
                        col_exhausted = True
                    continue

                if info:
                    mw_info = info
                    # If we matched M-W but didn't get audio, try the other key if available
                    if info.get("audioUrl"):
                        break
                time.sleep(0.06)

        if sd4_exhausted and col_exhausted and mw_info is None:
            mw_quota_stopped += 1

        syllables = (mw_info or {}).get("syllables") or (prev or {}).get("syllables") or item["word"]
        audio_url = (mw_info or {}).get("audioUrl") or (prev or {}).get("audioUrl") or ""
        origin = (prev or {}).get("origin") or (mw_info or {}).get("origin") or ""
        source = (mw_info or {}).get("source") or (prev or {}).get("source") or "school-list-pdf"
        if audio_url:
            mw_audio_found += 1

        existing_school[key] = {
            "id": 0,  # Assigned on save
            "word": item["word"],
            "alternateSpellings": item["alternateSpellings"],
            "tier": item["tier"],
            "isSchoolList": True,
            "spellingNote": item["spellingNote"],
            "sourcePage": item["sourcePage"],
            "partOfSpeech": item["partOfSpeech"],
            "syllables": syllables,
            "definition": item["definition"],
            "origin": origin,
            "sentence": (prev or {}).get("sentence", ""),
            "audioUrl": audio_url,
            "source": source,
        }

        if (sd4_calls + col_calls) % 50 == 0 and (sd4_calls + col_calls) > 0:
            save_merged_words(non_school_words, school_order, existing_school)
            print(
                f"  M-W progress: #{item['schoolNum']}/450 "
                f"(sd4 calls: {sd4_calls}, collegiate calls: {col_calls}, audio found: {mw_audio_found})",
                flush=True,
            )

    save_merged_words(non_school_words, school_order, existing_school)
    print(
        f"M-W phase done -> sd4 calls: {sd4_calls} (exhausted={sd4_exhausted}), "
        f"collegiate calls: {col_calls} (exhausted={col_exhausted}), "
        f"skipped due to both keys exhausted: {mw_quota_stopped}",
        flush=True,
    )

    # Step 2: Enrich missing sentences & clean origins using gemini-3.5-flash-lite in batches of 30
    need_gemini = [
        existing_school[k]
        for k in school_order
        if k in existing_school and (not existing_school[k].get("sentence") or not existing_school[k].get("origin"))
    ]

    if need_gemini:
        print(
            f"Enriching {len(need_gemini)} remaining incomplete school words with "
            f"{GEMINI_MODELS[_active_model_idx]} (batches of {GEMINI_BATCH_SIZE}, timeout={REQUEST_TIMEOUT}s, max_retries={MAX_RETRIES})...",
            flush=True,
        )
        batches = [need_gemini[i : i + GEMINI_BATCH_SIZE] for i in range(0, len(need_gemini), GEMINI_BATCH_SIZE)]
        done = 0
        for idx, batch in enumerate(batches, 1):
            gen_map = generate_batch_gemini(batch)
            for rec in batch:
                key = rec["word"].lower()
                g = gen_map.get(key, {})
                existing_school[key]["sentence"] = existing_school[key].get("sentence") or g.get("sentence", "").strip()
                existing_school[key]["origin"] = g.get("clean_origin", "").strip() or existing_school[key].get("origin", "")
            done += len(batch)
            save_merged_words(non_school_words, school_order, existing_school)
            active_name = GEMINI_MODELS[_active_model_idx] if _active_model_idx < len(GEMINI_MODELS) else "exhausted"
            print(f"  Gemini progress: {done}/{len(need_gemini)} ({idx}/{len(batches)} batches, model={active_name})", flush=True)

    final_words = save_merged_words(non_school_words, school_order, existing_school)
    school_final = [w for w in final_words if w.get("isSchoolList")]
    print(f"\nSaved {len(final_words)} total words to {WORDS_PATH}.")
    print(
        f"School list summary ({len(school_final)} words) -> "
        f"With definition: {sum(1 for w in school_final if w.get('definition'))} | "
        f"With sentence: {sum(1 for w in school_final if w.get('sentence'))} | "
        f"With origin: {sum(1 for w in school_final if w.get('origin'))} | "
        f"With audioUrl: {sum(1 for w in school_final if w.get('audioUrl'))}",
        flush=True,
    )
    print(
        f"Overall words.json summary ({len(final_words)} words) -> "
        f"With definition: {sum(1 for w in final_words if w.get('definition'))} | "
        f"With sentence: {sum(1 for w in final_words if w.get('sentence'))} | "
        f"With origin: {sum(1 for w in final_words if w.get('origin'))} | "
        f"With audioUrl: {sum(1 for w in final_words if w.get('audioUrl'))}",
        flush=True,
    )


if __name__ == "__main__":
    main()
