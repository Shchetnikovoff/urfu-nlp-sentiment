import csv, hashlib, json, random, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from config import INPUT
SEED = 1727
NAMES = """александр александра алексей андрей анна анатолий алина алла артур артем артём борис валерий валерия василий вера виктор виктория виталий владимир владислав галина георгий дарья даша даниил данил денис дмитрий дима екатерина катя евгений евгения елена лена елизавета лиза игорь иван ирина ира кирилл ксения ксюша лариса людмила максим маргарита марина мария маша михаил наталья наташа никита николай оксана олеся ольга оля павел петр пётр полина роман руслан светлана света сергей сережа серёжа софия татьяна таня тимофей федор фёдор юлия юля юрий яна alina anna elena irina maria olga natalia tatiana""".split()
PATTERNS = {
    "contact": re.compile(r"@|https?://|www\.|\+?\d[\d ()-]{5,}\d|\b\d{5,}\b", re.I),
    "name": re.compile(r"\b(?:" + "|".join(map(re.escape, NAMES)) + r")\b", re.I),
    "address_order": re.compile(r"\b(?:улица|ул\.|проспект|пр-т|переулок|индекс|квартира|кв\.|заказ\s*(?:номер|№)|паспорт)\b", re.I),
    "surname": re.compile(r"\b[А-ЯЁ][а-яё]{3,}(?:ова|ева|ина|ский|ская|енко|вич|ович|евна|овна)\b"),
}
def norm(text):
    return " ".join(re.findall("[а-яa-z]+", text.lower().replace("ё", "е")))

def main():
    (ROOT/"data").mkdir(exist_ok=True)
    (ROOT/"tests").mkdir(exist_ok=True)
    rng = random.Random(SEED)
    groups = defaultdict(list)
    pii = Counter()
    raw = Counter()
    with (INPUT / "rureviews/rureviews-posneg-filtered.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw[row["sentiment"]] += 1
            t = row["review"].strip()
            reasons = [name for name, p in PATTERNS.items() if p.search(t)]
            if reasons:
                pii.update(reasons)
                continue
            n = norm(t)
            if n:
                groups[n].append(row)
    rows = []
    conflicting = 0
    duplicates = 0
    for text, items in sorted(groups.items()):
        if len({r["sentiment"] for r in items}) > 1:
            conflicting += len(items)
            continue
        duplicates += len(items) - 1
        rows.append({"id": hashlib.sha256(text.encode()).hexdigest(), "text": items[0]["review"], "normalized": text, "label": items[0]["sentiment"]})
    splits = []
    for label in ("negative", "positive"):
        items = [r for r in rows if r["label"] == label]
        rng.shuffle(items)
        n = len(items)
        for i, row in enumerate(items):
            row["split"] = "train" if i < int(n*.8) else "validation" if i < int(n*.9) else "test"
            splits.append(row)
    selected = []
    for split, count in (("train", 1200), ("validation", 400), ("test", 600)):
        for label in ("negative", "positive"):
            items = [r for r in splits if r["split"] == split and r["label"] == label and 3 <= len(r["normalized"].split()) <= 14 and re.fullmatch(r"[а-яёА-ЯЁ\s.,!?:;()«»\"'…\-]+", r["text"])]
            rng.shuffle(items)
            assert len(items) >= count//2, (split, label, len(items))
            for voice_index, voice in enumerate(("denis", "dmitri")):
                block = items[voice_index*count//4:(voice_index+1)*count//4]
                for i, row in enumerate(block):
                    clip = dict(row, voice=voice, noisy=i < count//4*3//10)
                    clip["target_snr_db"] = rng.uniform(10, 20) if clip["noisy"] else None
                    selected.append(clip)
    for name, records in (("splits.jsonl", splits), ("audio-selection.jsonl", selected)):
        with (ROOT/"data"/name).open("w") as f:
            for row in records:
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
    sample = rng.sample(selected, 200)
    with (ROOT/"tests/pii-manual-sample.txt").open("w") as f:
        for i, row in enumerate(sample, 1):
            f.write(f'{i:03d} [{row["id"][:12]}] {row["text"]}\n')
    result = {"seed": SEED, "input_counts": dict(raw), "pii_pattern_matches": dict(pii), "excluded_unique_rows": sum(raw.values()) - sum(len(v) for v in groups.values()), "duplicates_removed": duplicates, "conflicting_rows_removed": conflicting, "split_counts": dict(Counter(r["split"] for r in splits)), "split_class_counts": dict(Counter(r["split"]+"/"+r["label"] for r in splits)), "audio_counts": dict(Counter(r["split"]+"/"+r["label"]+"/"+r["voice"] for r in selected)), "manual_sample_size": 200, "manual_review_record": "tests/pii-manual-review.md", "source_sha256": hashlib.sha256((INPUT/"rureviews/rureviews-posneg-filtered.tsv").read_bytes()).hexdigest()}
    (ROOT/"tests/pii-scan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(result, ensure_ascii=False))
if __name__ == "__main__":
    main()
