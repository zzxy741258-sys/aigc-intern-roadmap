import json
from pathlib import Path

path = Path("outputs/w11_human_label.jsonl")
text = path.read_text(encoding="utf-8")

rows = []
for line in text.splitlines():
    if line.strip():
        record = json.loads(line)
        rows.append(record)

valid_scores = {"0", "1", "2"}
valid_count = 0
agree_count = 0
first_difference = None

for row in rows:
    human = str(row.get("human")).strip()
    judge = row.get("judge")

    if human not in valid_scores or type(judge) not in (int, float) or not 0 <= judge <= 1:
        continue

    valid_count += 1

    # 沿用 w11_human_label.py 的三档要点覆盖规则。
    judge_level = 0 if judge == 0 else (1 if judge < 0.5 else 2)
    if int(human) == judge_level:
        agree_count += 1
    elif first_difference is None:
        first_difference = row

print(f"读入记录：{len(rows)} 条，有效配对：{valid_count} 条，"
      f"三档同分：{agree_count} 条，跳过：{len(rows) - valid_count} 条")

if valid_count > 0:
    print(f"三档完全一致率：{agree_count}/{valid_count} = {agree_count / valid_count:.1%}")
else:
    print("没有找到可比较的评分，请核对字段名和评分范围。")

if first_difference is not None:
    print("第一条评分不同的记录：", first_difference)
