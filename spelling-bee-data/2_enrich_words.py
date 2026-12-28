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

DAILY_MW_LIMIT_PER_KEY = 950  # Safe buffer under 1,000/day free cap
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

class GeneratedDetails(BaseModel):
    sentence: str
    clean_origin: str
    fallback_definition: str
    fallback_pos: str

def build_mw_audio_url(audio_code: str) -> str:
    """Constructs the official Merriam-Webster CDN MP3 URL per M-W API rules."""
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
    return f"https://merriam-webster.com{subdir}/{audio_code}.mp3"

def clean_mw_markup(text: str) -> str:
    """Strips Merriam-Webster formatting tokens like {bc}, {it}, {sx|...}."""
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

    url = f"https://dictionaryapi.com{ref}/json/{requests.utils.quote(word)}?key={key}"
    resp = requests.get(url, timeout=10)
    if resp.status_code != 200:
        return None, True

    data = resp.json()
    # If M-W returns a list of strings, the word isn't in this dictionary (only spelling suggestions)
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
    url = f"https://dictionaryapi.dev{requests.utils.quote(word)}"
    resp = requests.get(url, timeout=10)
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

def generate_with_gemini(word: str, definition: str, pos: str, raw_origin: str):
    if not gemini_client:
        return "", raw_origin, definition, pos

    prompt = (
        f"For the English spelling bee word '{word}' ({pos}): "
        f"Known definition: '{definition}'. Known raw etymology: '{raw_origin}'. "
        "Provide: (1) a clear, natural, age-appropriate example sentence using the exact word, "
        "(2) a concise 1-sentence language-of-origin summary (expanding abbreviations like 'L' to 'Latin'), "
        "and if the known definition or part of speech was empty, provide an accurate dictionary definition and part of speech."
    )
    try:
        res = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": GeneratedDetails,
            },
        )
        parsed = json.loads(res.text)
        return (
            parsed.get("sentence", ""),
            parsed.get("clean_origin", raw_origin),
            definition or parsed.get("fallback_definition", ""),
            pos or parsed.get("fallback_pos", ""),
        )
    except Exception as e:
        print(f"  [Gemini warning for '{word}']: {e}")
        return "", raw_origin, definition, pos

def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        base_words = json.load(f)

    existing = {}
    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                existing[item["word"].lower()] = item

    collegiate_calls = 0
    school_calls = 0
    results = []

    for idx, item in enumerate(base_words):
        key = item["word"].lower()
        if key in existing and existing[key].get("definition") and existing[key].get("sentence"):
            results.append(existing[key])
            continue

        # Stop cleanly if daily M-W quota is reached so you can resume tomorrow
        use_school = (item["tier"] == "1B" and bool(MW_SCHOOL_KEY))
        if use_school and school_calls >= DAILY_MW_LIMIT_PER_KEY:
            use_school = False
        if not use_school and MW_COLLEGIATE_KEY and collegiate_calls >= DAILY_MW_LIMIT_PER_KEY:
            print(f"\nReached daily Merriam-Webster limit ({DAILY_MW_LIMIT_PER_KEY} calls). Progress saved to {OUTPUT_PATH}. Run again tomorrow to continue!")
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
                "source": "gemini-fallback"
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
            "audioUrl": info.get("audioUrl", ""),
            "source": info.get("source", "")
        }
        results.append(enriched)
        existing[key] = enriched

        if len(results) % 10 == 0:
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Processed {len(results)}/{len(base_words)} words (M-W Collegiate: {collegiate_calls}, School: {school_calls})...")

        time.sleep(0.15)

    # Save final progress
    final_list = [existing[w["word"].lower()] for w in base_words if w["word"].lower() in existing]
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_list, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(final_list)} enriched words to {OUTPUT_PATH}.")

if __name__ == "__main__":
    main()
