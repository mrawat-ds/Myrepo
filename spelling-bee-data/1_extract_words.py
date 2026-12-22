import json
import re
import pdfplumber

PDF_PATH = "words_of_champions.pdf"
OUTPUT_PATH = "base_words.json"
TARGET_FONT = "Aptos-Narrow"
TARGET_SIZE = 11.0

def merge_adjacent_tokens(tokens, max_gap=6.0):
    """Merges horizontal tokens on the same line (such as 'OR word' or multi-word phrases)."""
    if not tokens:
        return []
    tokens = sorted(tokens, key=lambda w: (round(w["top"] / 2) * 2, w["x0"]))
    merged = []
    current = dict(tokens[0])

    for nxt in tokens[1:]:
        same_line = abs(nxt["top"] - current["top"]) <= 2.5
        gap = nxt["x0"] - current["x1"]
        if same_line and 0 <= gap <= max_gap:
            current["text"] = f"{current['text']} {nxt['text']}"
            current["x1"] = nxt["x1"]
        else:
            merged.append(current)
            current = dict(nxt)
    merged.append(current)
    return merged

def sort_by_columns(entries, col_width=130.0):
    """Sorts entries top-to-bottom within each vertical column before moving to the next column."""
    return sorted(entries, key=lambda e: (int(e["x0"] // col_width), e["top"]))

def extract_words():
    current_tier = "1B"
    seen = set()
    records = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            full_text = (page.extract_text() or "").lower()
            if "one bee" in full_text:
                current_tier = "1B"
            elif "two bee" in full_text:
                current_tier = "2B"
            elif "three bee" in full_text:
                current_tier = "3B"

            raw_words = page.extract_words(extra_attrs=["fontname", "size"])
            list_tokens = [
                w for w in raw_words
                if TARGET_FONT in w["fontname"]
                and not w["fontname"].endswith("-Bold")
                and round(w["size"], 1) == TARGET_SIZE
            ]

            merged_entries = merge_adjacent_tokens(list_tokens)
            ordered_entries = sort_by_columns(merged_entries)

            for entry in ordered_entries:
                raw = entry["text"].strip()

                # Check if this line is an "OR <variant>" continuation of the previous word
                if raw.startswith("OR ") and records:
                    variant = raw[3:].rstrip("*").strip()
                    if variant and variant not in records[-1]["alternateSpellings"]:
                        records[-1]["alternateSpellings"].append(variant)
                    continue

                cleaned = raw.rstrip("*").strip()
                lower = cleaned.lower()

                if len(cleaned) < 2 or cleaned.isdigit() or cleaned == "OR":
                    continue
                if not re.match(r"^[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s\-'\.]*$", cleaned):
                    continue

                spelling_note = ""
                if raw.endswith("**"):
                    spelling_note = "preferred_spelling"
                elif raw.endswith("*"):
                    spelling_note = "british_or_variant"

                if lower not in seen:
                    seen.add(lower)
                    records.append({
                        "id": len(records) + 1,
                        "word": cleaned,
                        "alternateSpellings": [],
                        "tier": current_tier,
                        "isSchoolList": len(records) < 450,
                        "spellingNote": spelling_note,
                        "sourcePage": page_num
                    })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"Done! Extracted {len(records)} unique entries to {OUTPUT_PATH}.")
    with_alts = sum(1 for r in records if r["alternateSpellings"])
    print(f"  Entries with OR alternate spellings: {with_alts}")
    for tier in ["1B", "2B", "3B"]:
        count = sum(1 for r in records if r["tier"] == tier)
        print(f"  {tier}: {count} entries")

if __name__ == "__main__":
    extract_words()
