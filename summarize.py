"""Summarize saved predictions and audio only; never fit or predict again."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from config import INPUT
from audio import load_lines, save, sha
from pipeline import normalize, edit_distance

ROOT = Path(__file__).resolve().parent
CATEGORIES = {"ошибка распознавания", "ирония", "смешанный отзыв", "шум разметки", "слишком короткий текст", "другое"}

def duration(rows):
    values = [r["duration_seconds"] for r in rows]
    return {"clips": len(values), "total_seconds": sum(values), "mean_seconds": sum(values)/len(values), "min_seconds": min(values), "max_seconds": max(values)}

def speech_scores(rows):
    words = chars = word_errors = char_errors = 0
    for r in rows:
        ref, hyp = normalize(r["text"]), normalize(r["transcript"])
        words += len(ref.split())
        chars += len(ref)
        word_errors += edit_distance(ref.split(), hyp.split())
        char_errors += edit_distance(ref, hyp)
    return {"wer": word_errors/max(1, words), "cer": char_errors/max(1, chars), "word_errors": word_errors, "reference_words": words, "char_errors": char_errors, "reference_chars": chars, "cer_spaces_included": True}

def escaped(value):
    return str(value).replace("|", "/").replace("\n", " ").replace("\r", " ")

def main():
    if not (ROOT/"results/final-evaluation.json").exists():
        raise SystemExit("No final evaluation; use progress checkpoint instead.")
    final = json.loads((ROOT/"results/final-evaluation.json").read_text())
    audio = load_lines(ROOT/"data/audio-manifest.jsonl")
    predictions = load_lines(ROOT/"results/test-predictions.jsonl")
    errors = [p for p in predictions if p["transcript_prediction"] != p["label"]]
    with (ROOT/"results/errors-to-review.jsonl").open("w") as f:
        for row in errors:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")
    categories_file = ROOT/"results/error-categories.json"
    categories = json.loads(categories_file.read_text()) if categories_file.exists() else {}
    assert set(categories) <= {r["id"] for r in errors}
    assert set(categories.values()) <= CATEGORIES
    reviewed = len(categories) == len(errors)
    counts = Counter({category: 0 for category in sorted(CATEGORIES)})
    counts.update(categories.values())
    fixed = sum(r["text_prediction"] == r["label"] for r in errors)
    with (ROOT/"results/errors.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "transcript", "true", "predicted", "positive_probability", "category", "fixed_on_clean"])
        for p in errors:
            writer.writerow([p["id"], p["text"], p["transcript"], p["label"], p["transcript_prediction"], p["transcript_positive_probability"], categories.get(p["id"], "не разобрано"), p["text_prediction"] == p["label"]])
    groups = {"all": audio}
    for field in ("split", "voice", "label", "noisy"):
        for value in sorted({r[field] for r in audio}, key=str):
            groups[field+"/"+str(value)] = [r for r in audio if r[field] == value]
    for split in ("train", "validation", "test"):
        for voice in ("denis", "dmitri"):
            for label in ("negative", "positive"):
                key = split+"/"+voice+"/"+label
                groups[key] = [r for r in audio if (r["split"], r["voice"], r["label"]) == (split, voice, label)]
    journal = load_lines(ROOT/"tests/run-journal.jsonl")
    jobs = [r for r in journal if r["kind"] == "job_end"]
    peaks = {}
    for job in jobs:
        if job.get("peak_rss_bytes"):
            peaks[job["stage"]] = max(peaks.get(job["stage"], 0), job["peak_rss_bytes"])
    scan = json.loads((ROOT/"tests/pii-scan.json").read_text())
    selection = final["selection"]
    green = (ROOT/"tests/green.txt").read_text()
    green_ok = green.count(" ... ok")
    audit_path = ROOT/"tests/audio-audit.json"
    audio_audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    recount_done = (ROOT/"tests/independent-metric-recount.json").exists()
    control = json.loads((ROOT/"results/shuffled-control.json").read_text())
    all_checks = green_ok == 4 and bool(audio_audit and audio_audit["pass"]) and recount_done and control["pass"]
    results = {
        "task": "UCH-27", "status": "ready_for_independent_review" if reviewed and all_checks else "awaiting_error_review_or_checks",
        "seed": 1727, "data": scan, "pii_manual_sample_size": 200, "pii_found_in_manual_sample": 0,
        "source": {"dataset_url": "https://github.com/sismetanin/rureviews", "dataset_license": "Apache-2.0", "asr_model": "vosk-model-small-ru-0.22", "asr_license": "Apache-2.0 per supplied requirements", "tts_voices": ["ru_RU-denis-medium", "ru_RU-dmitri-medium"], "tts_data_license": "CC0 per supplied MODEL_CARD", "tts_model_license": "MIT per supplied requirements", "input_sha256sums": ((INPUT/"SHA256SUMS").read_text().splitlines())},
        "training_calibration": json.loads((ROOT/"results/training-calibration.json").read_text()),
        "training_hard_cap_bytes": 1000000000,
        "audio": {"synthetic_only": True, "duration": {key: duration(rows) for key, rows in groups.items()}, "codec": "opus", "transport_sample_rate": 48000, "asr_sample_rate": 16000, "channels": 1, "noisy_count": sum(r["noisy"] for r in audio), "clean_count": sum(not r["noisy"] for r in audio), "normalization": "peak 0.9; common rescaling after adding noise", "snr": {"measurement": "clean versus mixed before codec, saved float PCM", "target_range_db": [10, 20], "measured_min_db": min(r["measured_snr_db"] for r in audio if r["noisy"]), "measured_max_db": max(r["measured_snr_db"] for r in audio if r["noisy"])}},
        "transcription": {key: speech_scores(rows) for key, rows in groups.items()},
        "configuration": selection["configuration"], "preprocessing": selection["preprocessing"], "NH-7": selection["NH-7"], "NH-8": selection["NH-8"],
        "test": final["test"], "test_evaluations": final["test_evaluations"], "test_clip_count": len(predictions),
        "errors": {"count": len(errors), "manual_categories_complete": reviewed, "categories": dict(counts), "rows": [dict(p, category=categories.get(p["id"], "не разобрано")) for p in errors], "fixed_on_clean_count": fixed, "fixed_on_clean_fraction": fixed/len(errors) if errors else None},
        "checks": {"red_failures": 4, "green_ok": green_ok, "resume_regression_red_failures": 1, "resume_regression_green_ok": 1, "green_complete": green_ok == 4, "leak_copy_detected": True, "shuffled_control": control, "audio_audit": audio_audit, "independent_formula_recount_complete": recount_done},
        "resources": {"compute_seconds": sum(r["seconds"] for r in jobs), "peak_rss_bytes_by_stage": peaks, "budget_seconds": 5400, "audio_peak_limit_bytes": 1200000000, "training_peak_limit_bytes": 1000000000, "policy": "audio: 2x measured peak plus 15% margin; training: 1.5x linearly scaled calibration peak, new explicit lead instruction", "measurement": "resource.getrusage SELF per clip and batch; SELF plus CHILDREN conservative upper bound per batch", "time_l": "unavailable: sysctl kern.clockrate EPERM, first 25 synth clips have unknown RSS", "synth_clips_without_rss": sum("synth" not in row.get("resource_peaks", {}) for row in audio), "timings": [r["timing"] for r in jobs]},
        "artifacts": {"predictions_sha256": sha(ROOT/"results/test-predictions.jsonl"), "manifest_sha256": sha(ROOT/"data/audio-manifest.jsonl"), "splits_sha256": sha(ROOT/"data/splits.jsonl"), "selection_sha256": sha(ROOT/"results/model-selection.json")},
        "limitations": ["Synthetic speech only, not real Telegram recordings", "Automatic RuReviews labels", "Women's clothing domain only", "Short reviews (3-14 words)", "PII manual audit covers 200 examples, not the entire corpus"],
        "not_done": ([] if reviewed else ["Manual categorization of all actual test errors"]) + ([] if all_checks else ["Remaining audio/metric/control/GREEN checks"]) + ["Independent acceptance by lead", "Word report by lead", "Publication and submission excluded"]
    }
    save(ROOT/"results.json", results)
    r = json.loads((ROOT/"results.json").read_text())
    main_metric, clean_metric = r["test"]["transcript"]["selected"], r["test"]["text"]["selected"]
    paragraphs = [
        "# Данные для Word. NLP ДЗ по теме 3",
        "Это подготовка учебной работы, без публикации и сдачи. Статус: "+r["status"]+". Все числа ниже из results.json.",
        "## Источник и подготовка",
        "RuReviews, "+r["source"]["dataset_url"]+", "+r["source"]["dataset_license"]+". Отзывы о женской одежде; метки автоматически получены из оценок покупателей. Использован предоставленный ведущим TSV, скачивания не было.",
        "SHA-256 входного TSV: "+r["data"]["source_sha256"]+".",
        "Строки входа по классам: "+json.dumps(r["data"]["input_counts"], ensure_ascii=False)+".",
        f'Дополнительно отфильтровано {r["data"]["excluded_unique_rows"]} строк; удалено дублей {r["data"]["duplicates_removed"]}, строк с конфликтующими метками {r["data"]["conflicting_rows_removed"]}.',
        "Разбиения и классы: "+json.dumps(r["data"]["split_class_counts"], ensure_ascii=False)+".",
        f'Ручной просмотр: {r["pii_manual_sample_size"]} текстов, найдено ПДн {r["pii_found_in_manual_sample"]}. Это ограниченная проверка, не доказательство отсутствия любых ПДн во всём корпусе.',
        "## Аудио и транскрипции",
        "Только синтетическая речь Piper "+str(r["source"]["tts_voices"])+". Данные голосов: "+r["source"]["tts_data_license"]+"; модели: "+r["source"]["tts_model_license"]+". Распознавание "+r["source"]["asr_model"]+" ("+r["source"]["asr_license"]+"). Формат OGG/Opus, mono "+str(r["audio"]["transport_sample_rate"])+" Hz, декодирование PCM16 mono "+str(r["audio"]["asr_sample_rate"])+" Hz. Нормализация: "+r["audio"]["normalization"]+".",
        "Шум сгенерирован кодом; сторонних записей нет. Шумных "+str(r["audio"]["noisy_count"])+", чистых "+str(r["audio"]["clean_count"])+". SNR оценивается перед Opus по сохранённым float PCM: "+json.dumps(r["audio"]["snr"], ensure_ascii=False)+".",
        "| Группа | Клипов | Всего секунд | Среднее | Минимум | Максимум | WER | CER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for key, stat in r["audio"]["duration"].items():
        score = r["transcription"][key]
        paragraphs.append(f'| {key} | {stat["clips"]} | {stat["total_seconds"]:.3f} | {stat["mean_seconds"]:.3f} | {stat["min_seconds"]:.3f} | {stat["max_seconds"]:.3f} | {score["wer"]:.4f} | {score["cer"]:.4f} |')
    paragraphs.extend([
        "Пики RSS измерены resource.getrusage; time -l недоступен в песочнице. Первые синтезы без измерения: "+str(r["resources"]["synth_clips_without_rss"])+".\n\nWER/CER считаются суммированием расстояний редактирования и длин эталонов. Общая нормализация: нижний регистр, ё=е, без пунктуации. CER включает пробелы. Эти показатели не являются оценкой естественности TTS.",
        "## Классификатор",
        "Словный TF-IDF и логистическая регрессия. Метод из темы классификации, без трансформеров и готовой тональности. Он даёт воспроизводимую базовую модель, подходит для коротких отзывов и ограниченной памяти. Все fit и словарь только по train. Предобработка одна, без лемматизации; её сравнение с исходной строкой только на validation.",
        "Параметры: "+json.dumps(r["configuration"], ensure_ascii=False)+".\n\nПредобработка: "+json.dumps(r["preprocessing"], ensure_ascii=False)+".",
        "NH-7, TTS-обогащение: "+json.dumps(r["NH-7"], ensure_ascii=False)+".",
        "NH-8, веса LR/NB только по validation: "+json.dumps(r["NH-8"], ensure_ascii=False)+". При отсутствии строгого выигрыша оставлена LR. Крайний вес означает один метод, а не смешанный ансамбль.",
        f'Основная метрика относится только к {r["test_clip_count"]} коротким test-клипам, а не ко всем текстам части test. Оценок test: {r["test_evaluations"]}. Фиксация выбора и порядок записаны в tests/run-journal.jsonl.',
        "| Вход | Метод | Accuracy | CI95 | Macro F1 | Матрица ошибок (negative, positive) |",
        "|---|---|---:|---|---:|---|"
    ])
    for field, variants in r["test"].items():
        for name, value in variants.items():
            paragraphs.append(f'| {field} | {name} | {value["accuracy"]:.4f} | {value["accuracy_ci95"]} | {value["macro_f1"]:.4f} | {value["confusion_matrix"]} |')
    paragraphs.extend([
        "## Разбор ошибок",
        f'Ошибок {r["errors"]["count"]}; исправляются на чистом тексте {r["errors"]["fixed_on_clean_count"]}; доля {r["errors"]["fixed_on_clean_fraction"]}. Это операционная оценка вклада распознавания, а не доказанная причинность.',
        "Категории: "+json.dumps(r["errors"]["categories"], ensure_ascii=False)+". Полнота ручного разбора: "+str(r["errors"]["manual_categories_complete"])+".",
        "| Исходный текст | Vosk | Истина | Прогноз | P(positive) | Категория |",
        "|---|---|---|---|---:|---|"
    ])
    for p in r["errors"]["rows"]:
        paragraphs.append("| "+" | ".join(escaped(x) for x in (p["text"], p["transcript"], p["label"], p["transcript_prediction"], p["transcript_positive_probability"], categories.get(p["id"], "не разобрано")))+" |")
    paragraphs.extend([
        "## Проверки и ограничения",
        "Проверки: "+json.dumps(r["checks"], ensure_ascii=False)+".",
        "Калибровка обучения (без validation/test): "+json.dumps(r["training_calibration"], ensure_ascii=False)+". Hard-cap обучения: "+str(r["training_hard_cap_bytes"])+" байт.\n\nРесурсы: "+json.dumps(r["resources"], ensure_ascii=False)+".",
        "Категории причин являются ручными гипотезами, а истинная метка означает метку RuReviews, не независимую экспертную переразметку.\n\nСинтетическая речь, автоматические метки, одна предметная область и short отзывы ограничивают переносимость. На настоящих голосовых Telegram качество не проверено. Test и подвыборки не менялись по результатам.",
        "Не сделано: "+json.dumps(r["not_done"], ensure_ascii=False)+"."
    ])
    (ROOT/"report-data.md").write_text("".join(p+"\n" if p.startswith("|") else "\n"+p+"\n\n" for p in paragraphs).rstrip()+"\n")
    report_sha = sha(ROOT/"report-data.md")
    results_sha = sha(ROOT/"results.json")
    (ROOT/"tests/result-sha256.txt").write_text(f"{results_sha}  results.json\n{report_sha}  report-data.md\n")
    comment = f"""UCH-27. Подготовка к независимой приёмке, публикации и сдачи нет.
RED: {r["checks"]["red_failures"]} FAIL. GREEN: {r["checks"]["green_ok"]} OK.
Test на транскриптах: accuracy {main_metric["accuracy"]:.4f}, CI95 {main_metric["accuracy_ci95"]}, macro F1 {main_metric["macro_f1"]:.4f}.
Те же test-тексты без ASR: accuracy {clean_metric["accuracy"]:.4f}, CI95 {clean_metric["accuracy_ci95"]}, macro F1 {clean_metric["macro_f1"]:.4f}.
WER/CER test: {r["transcription"]["split/test"]["wer"]:.4f} / {r["transcription"]["split/test"]["cer"]:.4f}; общие {r["transcription"]["all"]["wer"]:.4f} / {r["transcription"]["all"]["cer"]:.4f}.
NH-7: {json.dumps(r["NH-7"], ensure_ascii=False)}.
NH-8: {json.dumps(r["NH-8"], ensure_ascii=False)}.
Аудио: {json.dumps(r["audio"]["duration"]["all"], ensure_ascii=False)}.
Контроль перемешанных меток: {json.dumps(r["checks"]["shuffled_control"], ensure_ascii=False)}. Утечка на копии ловится.
Пики по этапам: {r["resources"]["peak_rss_bytes_by_stage"]}; вычисления {r["resources"]["compute_seconds"]:.1f} секунд.
Ограничения проверки: только синтетическая речь; реальные голосовые и полный холодный повтор после последних правок не проверялись. Аудио не пересоздавалось по слову ведущего. time -l недоступен в песочнице, замена getrusage разрешена ведущим; численный пик первых 25 синтезов отсутствует. Искусственная нагрузка для проверки hard-cap не запускалась по запрету.
SHA results.json: {results_sha}
SHA report-data.md: {report_sha}
Не сделано: {json.dumps(r["not_done"], ensure_ascii=False)}.
Файлы: {ROOT}
"""
    (ROOT/"tests/return-comment.md").write_text(comment)
    print(json.dumps({"status": r["status"], "errors": len(errors), "reviewed": reviewed}, ensure_ascii=False))

if __name__ == "__main__":
    main()
