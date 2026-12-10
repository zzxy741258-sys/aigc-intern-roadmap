"""站5 稳定性探测：判分能不能复现 + 思考档位的真实代价

三个问题一次答完：
  1) 同一条样本连调 3 次，分数是否完全一致？
     → 不一致就必须「多次取中位数」，成本翻倍，得提前知道
  2) low / default / high 三个思考档位，分数是否一致？
     → 一致就用最便宜的档
  3) 各档位实际花多少 reasoning token、多少秒？
     → 直接乘出 200 次调用的总成本

用法（PowerShell）：
  $env:ZHIPU_API_KEY="你的key"
  D:\\anaconda3\\envs\\aigc\\python.exe src\\w11_judge_stability.py
"""
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
REPEAT = 3

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "outputs" / "preds" / "base.jsonl"

LEVELS = [("low", {"type": "low"}),
          ("default", None),
          ("high", {"type": "high"})]

SYS = (
    "你是严格的医学答案评审。只输出一个 JSON 对象，不要解释、不要 markdown 代码块。\n"
    '字段固定：{"correctness": 1-5 整数, "completeness": 1-5 整数, '
    '"hallucination": 0 或 1, "reason": 20 字以内中文}\n'
    "correctness=内容是否有错；completeness=是否覆盖参考要点；"
    "hallucination=1 表示出现参考答案未提及且可能错误的断言。"
)


def judge(cli, row, level, idx):
    kw = {"extra_body": {"thinking": level}} if level else {}
    t0 = time.time()
    r = cli.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYS},
                  {"role": "user", "content":
                   f"【问题】{row['q']}\n【参考答案】{row['ref']}\n【待评答案】{row['pred']}"}],
        temperature=0,
        max_tokens=2048,
        response_format={"type": "json_object"},
        **kw,
    )
    el = time.time() - t0
    u = r.usage.model_dump()
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    txt = r.choices[0].message.content or ""
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return el, rt, None, txt[:80]
    return el, rt, obj, obj.get("reason", "")


def main():
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    rows = [json.loads(l) for l in open(PRED, encoding="utf-8") if l.strip()]
    row = rows[0]
    print(f"样本: {row['q'][:40]}")
    print(f"参考 {len(row['ref'])} 字 / 待评 {len(row['pred'])} 字")
    print(f"每档重复 {REPEAT} 次，共 {len(LEVELS)*REPEAT} 次调用\n")

    summary = {}
    for name, lv in LEVELS:
        print(f"=== thinking={name} ===")
        times, rts, scores = [], [], []
        for i in range(REPEAT):
            try:
                el, rt, obj, note = judge(cli, row, lv, i)
            except Exception as e:
                print(f"  第{i+1}次 失败: {type(e).__name__}: {e}")
                break
            times.append(el)
            rts.append(rt)
            if obj:
                s = (obj.get("correctness"), obj.get("completeness"), obj.get("hallucination"))
                scores.append(s)
                print(f"  第{i+1}次 {el:5.2f}s  reason_tok={rt:4d}  分数={s}  {note}")
            else:
                print(f"  第{i+1}次 {el:5.2f}s  reason_tok={rt:4d}  !!! 解析失败 {note}")
        if not scores:
            print("  该档位全部失败，跳过\n")
            continue
        agree = len(set(scores)) == 1
        summary[name] = dict(t=st.mean(times), rt=st.mean(rts), scores=scores, agree=agree)
        print(f"  → 平均 {st.mean(times):.2f}s  reason_tok 平均 {st.mean(rts):.0f}  "
              f"{REPEAT}次一致: {'是' if agree else '否'}\n")

    print("=" * 62)
    print(f"{'档位':<10}{'秒/次':>8}{'reason_tok':>12}{'重复一致':>10}{'200次估时':>12}")
    print("-" * 62)
    for k, v in summary.items():
        print(f"{k:<10}{v['t']:>8.2f}{v['rt']:>12.0f}"
              f"{'是' if v['agree'] else '否':>10}{v['t']*200/60:>10.0f} 分")

    all_scores = {k: tuple(v["scores"][0]) for k, v in summary.items()}
    print(f"\n各档位首次分数: {all_scores}")
    if len(set(all_scores.values())) == 1:
        print("→ 三档分数一致：可用 low，省时省钱")
    else:
        print("→ 档位之间分数不同：需要判断哪档更接近人工，不能只看便宜")


if __name__ == "__main__":
    main()
