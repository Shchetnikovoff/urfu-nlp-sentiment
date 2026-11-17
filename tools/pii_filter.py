# Public-review contact/name filter. Selection rules unchanged.
import csv, re, sys, collections, hashlib
csv.field_size_limit(10**8)
src, dst, rep = sys.argv[1:4]
NAMES = """Александр Алексей Анатолий Андрей Антон Артём Артем Борис Вадим Валентин Валерий Василий Виктор Виталий Владимир Владислав Вячеслав Геннадий Георгий Григорий Даниил Денис Дмитрий Евгений Егор Иван Игорь Илья Кирилл Константин Леонид Максим Михаил Никита Николай Олег Павел Пётр Петр Роман Руслан Сергей Станислав Степан Тимур Фёдор Федор Юрий Ярослав
Александра Алина Алла Алёна Алена Анастасия Ангелина Анна Антонина Валентина Валерия Вера Вероника Виктория Галина Дарья Диана Ева Евгения Екатерина Елена Елизавета Жанна Зинаида Зоя Инна Ирина Карина Кристина Ксения Лариса Лидия Любовь Людмила Маргарита Марина Мария Милана Надежда Наталья Наталия Нина Оксана Олеся Ольга Полина Раиса Светлана Снежана Софья София Тамара Татьяна Ульяна Юлия Яна
Саша Сашенька Лена Леночка Оля Олечка Таня Танечка Наташа Маша Машенька Катя Катюша Настя Света Ира Юля Даша Аня Анечка Галя Люда Надя Вика Ксюша Женя Дима Серёжа Сережа Миша Лёша Леша Андрюша Ваня Коля Паша Вова""".split()
pat = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "url": re.compile(r"(https?://|www\.)\S+|\b\S+\.(ru|com|net|org|рф)\b", re.I),
    "handle": re.compile(r"(?<!\w)@\w{3,}"),
    "phone": re.compile(r"(\+?\d[\d\s()\-]{8,}\d)"),
    "long_digits": re.compile(r"\d{6,}"),
    "name": re.compile(r"\b(" + "|".join(NAMES) + r")\b"),
}
rd = csv.reader(open(src, encoding="utf-8"), delimiter="\t")
hdr = next(rd)
cnt = collections.Counter(); kept = collections.Counter(); ex = collections.defaultdict(list)
output_file = open(dst, "w", encoding="utf-8", newline="")
w = csv.writer(output_file, delimiter="\t")
w.writerow(hdr)
for row in rd:
    if len(row) != 2 or row[1] not in ("positive", "negative"):
        cnt["other_class_or_bad"] += 1; continue
    hits = [k for k, p in pat.items() if p.search(row[0])]
    if hits:
        for h in hits: cnt[h] += 1
        cnt["dropped"] += 1
        if len(ex[hits[0]]) < 3: ex[hits[0]].append(pat[hits[0]].search(row[0]).group(0))
        continue
    kept[row[1]] += 1; w.writerow(row)
output_file.close()
with open(rep, "w", encoding="utf-8") as f:
    f.write(f"source sha256 {hashlib.sha256(open(src,'rb').read()).hexdigest()}\n")
    f.write(f"filtered sha256 {hashlib.sha256(open(dst,'rb').read()).hexdigest()}\n")
    f.write(f"kept {dict(kept)}\ncounts {dict(cnt)}\n")
    f.write("пример совпадения по типу (только сам фрагмент): " + "; ".join(f"{k}: {len(v)} шт." for k, v in ex.items()) + "\n")
print(open(rep, encoding="utf-8").read())
