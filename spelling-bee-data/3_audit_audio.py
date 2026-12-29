import argparse
import json
import os
import re
import unicodedata

WORDS_PATH = "words.json"

# Known valid M-W recordings whose audio filename uses a homophone, alternate spelling,
# or addendum code rather than the word's literal leading letters.
KNOWN_VALID_CODES = {
    ("bundt", "bunt0001"),
    ("chimera", "chimae01"),
    ("evo-devo", "evo-devo_1"),
    ("victimology", "add96022"),
    ("bosc", "bosk0001"),
    ("hamtramck", "ggham01v"),
    ("krewe", "crew0001"),
    ("mooc", "mook0001"),
}


def norm_alnum(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_valid_mw_filename(word: str, mp3_code: str) -> bool:
    """Return True if the M-W .mp3 code matches standard M-W naming rules for `word`."""
    c = mp3_code.lower()
    if (word.lower(), c) in KNOWN_VALID_CODES:
        return True

    w_ascii = unicodedata.normalize("NFKD", word)
    w_ascii = "".join(ch for ch in w_ascii if not unicodedata.combining(ch)).lower()
    w_alnum = re.sub(r"[^a-z0-9]", "", w_ascii)
    w_under = re.sub(r"[^a-z0-9_]", "", re.sub(r"[\s\-']+", "_", w_ascii))

    # Strip M-W leading edition/category prefixes: 9 (9th ed), gg (geo), bix (bio), fw (foreign)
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
        # Exact full-word match (e.g. babka.mp3)
        if cand == w_alnum or cand == w_under:
            return True
        # Exact 6-char prefix match (alphanumeric or space/hyphen/apostrophe -> underscore)
        if len(w_alnum) >= 6 and cand.startswith(w_alnum[:6]):
            return True
        if len(w_under) >= 6 and cand.startswith(w_under[:6]):
            return True
        # Apostrophe + space -> double underscore (e.g. ca'canny -> ca__ca01)
        if "'" in w_ascii and cand.startswith(re.sub(r"[^a-z0-9_]", "", w_ascii.replace("'", "__"))[:6]):
            return True
        # Short single word (<6 chars) zero- or underscore-padded before digits (e.g. adage001, 9koin_01)
        if (
            " " not in w_ascii.strip()
            and len(w_alnum) < 6
            and (
                re.match(r"^" + re.escape(w_alnum) + r"[0_]*\d", cand)
                or (len(w_alnum) == 5 and cand.startswith(w_alnum[:4] + "_"))
            )
        ):
            return True
        # 5-char stem + digits + dict tag (e.g. aerop04m, disne03v, exten01ld, dilap1s3)
        if (
            len(w_alnum) >= 5
            and (cand.startswith(w_alnum[:5]) or cand.startswith(w_under[:5]))
            and re.match(r"^[a-z_]{5}\d", cand)
        ):
            return True
        # 4-char stem + digits + alpha tag (e.g. berb01vr)
        if (
            len(w_alnum) >= 4
            and cand.startswith(w_alnum[:4])
            and re.match(r"^[a-z_]{4}\d+[a-z]+$", cand)
        ):
            return True

    return False


def audit_words(entries: list[dict]):
    mismatches = []
    for entry in entries:
        audio_url = entry.get("audioUrl", "")
        if not audio_url:
            continue

        word = entry["word"]
        syl_clean = entry.get("syllables", "").replace("·", "")
        mp3_code = os.path.basename(audio_url).replace(".mp3", "")

        reasons = []
        if norm_alnum(syl_clean) != norm_alnum(word):
            reasons.append(f"syllables '{syl_clean}' != word '{word}'")
        if not is_valid_mw_filename(word, mp3_code):
            reasons.append(f"mp3 '{mp3_code}' prefix mismatch")

        if reasons:
            mismatches.append((entry, syl_clean, mp3_code, "; ".join(reasons)))

    return mismatches


def main():
    parser = argparse.ArgumentParser(description="Audit and clean mismatched audioUrl entries in words.json.")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Clear audioUrl to '' for all mismatched entries and save words.json.",
    )
    args = parser.parse_args()

    with open(WORDS_PATH, "r", encoding="utf-8") as f:
        entries = json.load(f)

    before_audio = sum(1 for x in entries if x.get("audioUrl"))
    mismatches = audit_words(entries)

    print(f"Total entries: {len(entries)}")
    print(f"With audioUrl (before): {before_audio}")
    print(f"Mismatched audioUrl entries found: {len(mismatches)}\n")

    for idx, (entry, syl_clean, mp3_code, reason) in enumerate(mismatches, 1):
        print(f"{idx:3d}. #{entry['id']:4d} {entry['word']:22s} | syl={syl_clean:20s} | mp3={mp3_code:12s} | {reason}")

    if args.fix and mismatches:
        for entry, _, _, _ in mismatches:
            entry["audioUrl"] = ""

        tmp_path = WORDS_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, WORDS_PATH)

        after_audio = sum(1 for x in entries if x.get("audioUrl"))
        print(f"\nCleared {len(mismatches)} mismatched audioUrl values and saved {WORDS_PATH}.")
        print(f"With audioUrl (after): {after_audio}")


if __name__ == "__main__":
    main()
