import json
import os
import re
import pdfplumber

PDF_PATH = "450_school_words.pdf"
WORDS_PATH = "words.json"


def extract_school_words(pdf_path: str) -> list[dict]:
    """Extract all 450 numbered study words (and OR alternate spellings) from the PDF table."""
    extracted = []
    seen_nums = set()

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                for row in table:
                    if not row or len(row) < 2:
                        continue
                    col_num = (row[0] or "").strip()
                    col_word = (row[1] or "").strip()
                    if not re.match(r"^\d+\.?$", col_num):
                        continue

                    num = int(col_num.rstrip("."))
                    if num in seen_nums:
                        continue
                    seen_nums.add(num)

                    # Split multi-spelling entries separated by 'OR' (e.g. 'kerosene**\nOR kerosine')
                    raw_variants = re.split(r"\s+OR\s+", col_word)
                    variants = []
                    for part in raw_variants:
                        cleaned = re.sub(r"\s+", " ", part).strip().rstrip("*").strip()
                        if cleaned:
                            variants.append(cleaned)

                    extracted.append({
                        "num": num,
                        "raw": col_word,
                        "variants": variants,
                        "page": page_num,
                    })

    extracted.sort(key=lambda x: x["num"])
    return extracted


def main():
    school_entries = extract_school_words(PDF_PATH)
    print(f"Extracted {len(school_entries)} study words from {PDF_PATH}.")

    # Build lookup from every lowercased variant -> school entry num(s)
    school_variant_to_nums: dict[str, set[int]] = {}
    for s in school_entries:
        for v in s["variants"]:
            school_variant_to_nums.setdefault(v.lower(), set()).add(s["num"])

    with open(WORDS_PATH, "r", encoding="utf-8") as f:
        words = json.load(f)

    # Reset isSchoolList to False for all entries, then tag matches
    matched_school_nums: set[int] = set()
    tagged_count = 0

    for entry in words:
        entry["isSchoolList"] = False
        candidates = {entry["word"].strip().lower()}
        for alt in entry.get("alternateSpellings", []):
            if alt and alt.strip():
                candidates.add(alt.strip().lower())

        hit_nums = set()
        for cand in candidates:
            if cand in school_variant_to_nums:
                hit_nums.update(school_variant_to_nums[cand])

        if hit_nums:
            entry["isSchoolList"] = True
            tagged_count += 1
            matched_school_nums.update(hit_nums)

    # Save updated words.json atomically
    tmp_path = WORDS_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(words, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, WORDS_PATH)

    unmatched = [s for s in school_entries if s["num"] not in matched_school_nums]

    print(f"Total entries in {WORDS_PATH}: {len(words)}")
    print(f"Total isSchoolList: true entries tagged in {WORDS_PATH}: {tagged_count}")
    print(f"School PDF words matched: {len(matched_school_nums)}/{len(school_entries)}")
    print(f"Unmatched words from {PDF_PATH}: {len(unmatched)}")

    if unmatched:
        print("\nUnmatched study words:")
        for s in unmatched:
            label = " OR ".join(s["variants"])
            print(f"  #{s['num']:3d} (p.{s['page']:2d}): {label}")


if __name__ == "__main__":
    main()
