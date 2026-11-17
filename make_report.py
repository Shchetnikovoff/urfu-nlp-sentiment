"""Export a resource-stop handoff; never compute test metrics before model freeze."""
import json
from pathlib import Path
from audio import load_lines, sha
ROOT = Path(__file__).resolve().parent

def main():
    if (ROOT/"tests/run.lock").exists():
        raise SystemExit("Run is active; use results/progress.json instead of a final handoff.")
    if (ROOT/"results/final-evaluation.json").exists():
        from summarize import main as summarize
        summarize()
        return
    if (ROOT/"results/test-started.json").exists():
        raise SystemExit("Test started but did not finish. Inspect predictions; never evaluate it again.")
    from run import checkpoint
    progress = checkpoint("stopped_before_training")
    journal = load_lines(ROOT/"tests/run-journal.jsonl")
    stops = [r for r in journal if r["kind"] in {"resource_stop", "budget_stop"}]
    assert stops, "No resource or budget stop recorded"
    stopped_stage = stops[-1].get("stage", "classify")
    memory = next(r for r in reversed(journal) if r["kind"] == "memory" and r.get("stage") == stopped_stage)
    encoded = [json.loads(p.read_text()) for p in (ROOT/"data/audio").glob("*.encoded.json")]
    durations = [r["duration_seconds"] for r in encoded]
    duration = {"clips": len(durations), "total_seconds": sum(durations), "mean_seconds": sum(durations)/len(durations) if durations else None, "min_seconds": min(durations) if durations else None, "max_seconds": max(durations) if durations else None}
    green = (ROOT/"tests/green.txt").read_text()
    scan = json.loads((ROOT/"tests/pii-scan.json").read_text())
    quality_path = ROOT/"results/asr-quality.json"
    quality = json.loads(quality_path.read_text()) if quality_path.exists() else {}
    from summarize import duration as audio_duration
    groups = {"all": encoded}
    for field in ("split", "voice", "label"):
        for value in sorted({row[field] for row in encoded}, key=str):
            groups[field+"/"+str(value)] = [row for row in encoded if row[field] == value]
    duration_groups = {key: audio_duration(rows) for key, rows in groups.items() if rows}
    result = {"task": "UCH-27", "status": "incomplete_resource_stop_before_training", "seed": 1727, "data": scan, "progress": progress, "last_completed_stage": "Vosk" if progress["recognized"] else "audio preparation", "audio_duration": duration, "audio_duration_by_group": duration_groups, "test_evaluations": 0, "test_accuracy_transcript": None, "test_accuracy_clean": None, "test_ci95": None, "macro_f1": None, "WER": quality.get("all", {}).get("wer"), "CER": quality.get("all", {}).get("cer"), "asr_quality": quality, "speech_metric_status": "intrinsic ASR quality only; no sentiment model, no sentiment test; not used for model selection", "NH-7": "not_run", "NH-8": "not_run", "checks": {"red_failures": 4, "green_ok": green.count(" ... ok"), "resume_regression_ok": "OK" in (ROOT/"tests/resume-green.txt").read_text(), "leak_copy_detected": True, "shuffled_labels": "not_run", "audio_audit": json.loads((ROOT/"tests/audio-audit.json").read_text()) if (ROOT/"tests/audio-audit.json").exists() else None}, "stop": stops[-1], "last_memory": memory, "not_done": ["Sentiment classifier and preprocessing comparison", "NH-7 enrichment and NH-8 ensemble comparison", "Single held-out test evaluation and CI/F1", "Test error categorization", "Shuffled-label training control", "Independent acceptance", "Word report by lead"]}
    (ROOT/"results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    r = json.loads((ROOT/"results.json").read_text())
    p = r["progress"]
    report = f"""# UCH-27. Материалы для Word, работа не завершена

Остановлено перед обучением классификатора по ограничению памяти. Это промежуточный результат, не готовый отчёт для сдачи. Все числа ниже из results.json.
Источник RuReviews: https://github.com/sismetanin/rureviews, Apache-2.0. Отзывы о женской одежде с автоматическими метками negative/positive. Только синтетические голоса Piper denis/dmitri, реальные Telegram-записи не использовались. Предобработка и метод TF-IDF/LR остаются зафиксированными в принятом плане, ещё не запускались.
Входной TSV SHA: {r["data"]["source_sha256"]}.
Строки по классам: {r["data"]["input_counts"]}. Дополнительно исключено {r["data"]["excluded_unique_rows"]}, дублей {r["data"]["duplicates_removed"]}, строк с конфликтующими метками {r["data"]["conflicting_rows_removed"]}.
Разбиения: {r["data"]["split_class_counts"]}. Просмотр случайных текстов и данные ПДн-проверки в tests/pii-manual-review.md.

Синтезировано {p["synthesized"]}, преобразовано {p["encoded"]}, распознано {p["recognized"]} клипов. Метаданные декодированного аудио: {r["audio_duration"]}. Формат и исходники сохраняются в data/audio/.
Пики по этапам (байты): {p["peak_rss_bytes_by_stage"]}. Вычисления {p["compute_seconds"]:.3f} секунд.
time -l недоступен в песочнице; измеритель заменён по разрешению ведущего на resource.getrusage. Первые синтезы без численного пика отдельно отмечены в tests/resource-clarification.md.

Последняя проверка: headroom {r["last_memory"]["sample"]["headroomBytes"]} байт; для первой порции classify требуется {r["last_memory"]["required_headroom_bytes"]} байт. Причина остановки: {r["stop"]["reason"]}.
RED: {r["checks"]["red_failures"]} FAIL. Текущий GREEN: {r["checks"]["green_ok"]} OK. Регрессионная проверка продолжения: {r["checks"]["resume_regression_ok"]}. Утечка на испорченной копии ловится, обучение с перемешанными метками не запускалось.
Количество оценок test классификатора: {r["test_evaluations"]}. Accuracy, CI и F1 не заявляются. Объективная оценка самого распознавания (без классификатора): WER {r["WER"]}, CER {r["CER"]}; по группам {r["asr_quality"]}. Эти числа не использовались для выбора параметров.\nДлительности по группам: {r["audio_duration_by_group"]}.
NH-7: {r["NH-7"]}; NH-8: {r["NH-8"]}. Разбор ошибок классификации невозможен без предсказаний.
Ограничения будущего эксперимента: синтетическая речь, автоматические метки, одна товарная область, short отзывы. Полного ручного просмотра всех данных не было.
Не сделано: {r["not_done"]}.
"""
    (ROOT/"report-data.md").write_text(report)
    hashes = {name: sha(ROOT/name) for name in ("results.json", "report-data.md")}
    (ROOT/"tests/result-sha256.txt").write_text("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
    comment = f"""UCH-27. Промежуточный результат, ресурсный стоп перед обучением. Работа не завершена.
RED: {r["checks"]["red_failures"]} FAIL; GREEN: {r["checks"]["green_ok"]} OK. Дополнительный регрессионный тест продолжения OK. Копия с утечкой test в train отвергнута; обучение с перемешанными метками не запускалось.
Сохранено: синтез {p["synthesized"]}, OGG/Opus и WAV {p["encoded"]}, Vosk {p["recognized"]}. Длительности: {r["audio_duration"]}.
Accuracy test на транскриптах/чистом тексте с CI, macro F1: не проверено. Test классификатора оценён {r["test_evaluations"]} раз. WER/CER распознавателя по всем клипам: {r["WER"]} / {r["CER"]}; это независимая от обучения оценка ASR, для выбора модели не использовалась. NH-7 и NH-8: не запускались.
Вычисления {p["compute_seconds"]:.1f} с; пики (байты): {p["peak_rss_bytes_by_stage"]}. Измеритель resource.getrusage разрешён ведущим после EPERM у time -l, отказ сохранён. Первые 25 синтезов имеют неизвестный численный пик.
Три ожидания по 5 минут не дали запаса для первого classify: последнее headroom {r["last_memory"]["sample"]["headroomBytes"]} байт при требуемых {r["last_memory"]["required_headroom_bytes"]}. Автоперезапуска нет, чужие процессы не трогал. Все клипы сохранены и при продолжении будут пропущены.
SHA256 results.json: {hashes["results.json"]}
SHA256 report-data.md: {hashes["report-data.md"]}
Не сделано: {r["not_done"]}.
Файлы: {ROOT}. Публикации, отправки, сети и изменений общей таблицы не было.
"""
    (ROOT/"tests/return-comment.md").write_text(comment)
    print(json.dumps({"status": r["status"], "hashes": hashes}))

if __name__ == "__main__":
    main()
