"""探智谱 GLM-5.3 的思考档位参数（第二版）

上一轮结论：
  thinking="low"          → JSON parse error（它要对象）
  thinking={"type":"low"} → 400 请使用 low、high 或 max（type 的值不对）
推断：low/high/max 是 reasoning_effort 的取值（OpenAI 标准参数，智谱把 medium 换成了 max）

这轮用真实复杂样本测（简单样本测不出档位差异）。
"""
import json
import os
import sys
import time
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]

# (显示名, 方式, 值)  方式: "sdk"=直接传参  "body"=塞 extra_body  "none"=默认
CANDS = [
    ("sdk reasoning_effort=low",   "sdk",  "low"),
    ("sdk reasoning_effort=max",   "sdk",  "max"),
    ("body reasoning_effort=low",  "body", {"reasoning_effort": "low"}),
    ("默认（无参数）",               "none", None),
]


def main():
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    # 用真实复杂样本，长度接近实际判分场景
    rows = [json.loads(l) for l in open(ROOT / "outputs/preds/base.jsonl", encoding="utf-8") if l.strip()]
    row = rows[0]
    sys_p = ("你是严格的医学答案评审。只输出一个 JSON 对象，不要解释。\n"
             '字段：{"correctness":1-5,"completeness":1-5,"hallucination":0或1,"reason":20字内}')
    msg = [{"role": "system", "content": sys_p},
           {"role": "user", "content":
            f"【问题】{row['q']}\n【参考答案】{row['ref']}\n【待评答案】{row['pred']}"}]

    print(f"样本: {row['q'][:36]}  参考{len(row['ref'])}字/待评{len(row['pred'])}字\n")
    print(f"{'写法':<28}{'结果':>6}{'reason_tok':>12}{'秒':>7}   分数")
    print("-" * 74)
    for name, mode, val in CANDS:
        if mode == "sdk":
            kw = {"reasoning_effort": val}
        elif mode == "body":
            kw = {"extra_body": val}
        else:
            kw = {}
        t0 = time.time()
        try:
            r = cli.chat.completions.create(
                model=MODEL, messages=msg, temperature=0,
                max_tokens=2048, response_format={"type": "json_object"}, **kw)
        except Exception as e:
            m = str(e)
            short = m.split("- ")[-1][:36].replace("\n", " ") if "- " in m else m[:36]
            print(f"{name:<28}{'失败':>6}{'-':>12}{time.time()-t0:>7.2f}   {short}")
            continue
        el = time.time() - t0
        u = r.usage.model_dump()
        rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        try:
            o = json.loads(r.choices[0].message.content or "")
            s = f"({o.get('correctness')},{o.get('completeness')},{o.get('hallucination')})"
        except Exception:
            s = "解析失败"
        print(f"{name:<28}{'OK':>6}{rt:>12}{el:>7.2f}   {s}")


if __name__ == "__main__":
    main()
