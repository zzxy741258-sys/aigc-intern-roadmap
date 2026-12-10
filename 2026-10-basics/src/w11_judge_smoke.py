"""站5 前置体检：验证智谱 API 可用 + 能否稳定输出结构化 JSON

要验两件事，第二件是硬前提：
  1) 连通性：key 对不对、base_url 对不对、模型名对不对
  2) JSON 可控性：judge 的分数要靠解析字段拿，模型必须能按 schema 返回

GLM-5.x 是推理模型：返回里除 content 外还有 reasoning_content（思考过程），
思考也消耗 max_tokens。max_tokens 给小了会「token 用完、content 还是空」。

用法（PowerShell）：
  $env:ZHIPU_API_KEY="你的key"
  D:\\anaconda3\\envs\\aigc\\python.exe src\\w11_judge_smoke.py

可选：
  --model glm-5.3-flash    指定模型名（默认自动挑含 flash 的）
  --list                   只列可用模型
  --try-nothink            试一次「关闭思考」的参数是否被支持
"""
import argparse
import json
import os
import sys
import time

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"


def mask(k):
    return k[:4] + "*" * 8 + k[-4:] if len(k) > 12 else "***"


def show_msg(msg, tag=""):
    """打印 message 的所有非空字段，定位 content 为空的原因"""
    d = msg.model_dump()
    filled = [k for k, v in d.items() if v]
    print(f"   {tag}非空字段: {filled}")
    rc = d.get("reasoning_content")
    if rc:
        print(f"   {tag}reasoning({len(rc)}字): {rc[:60]}...")
    print(f"   {tag}content: {d.get('content')!r}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("ZHIPU_MODEL", ""))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--try-nothink", action="store_true")
    a = ap.parse_args()

    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 环境变量 ZHIPU_API_KEY 是空的")
        print('   PowerShell 里先执行：$env:ZHIPU_API_KEY="你的key"')
        sys.exit(1)

    print(f"key       : {mask(key)}")
    print(f"base_url  : {BASE_URL}")
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    # ---------- 1) 列模型 ----------
    ids = []
    try:
        ids = [m.id for m in cli.models.list().data]
        print(f"\n=== 可用模型（{len(ids)} 个）===")
        for i in sorted(ids):
            print("  ", i)
    except Exception as e:
        print(f"   列不出来：{type(e).__name__}: {e}")

    if a.list:
        return

    model = a.model or next((i for i in sorted(ids) if i.endswith("-flash")), "glm-5.3-flash")
    print(f"\n使用模型: {model}")

    # ---------- 2) 连通性（max_tokens 给够，否则被思考吃光）----------
    print("\n=== 测试 1：连通性（max_tokens=256）===")
    t0 = time.time()
    try:
        r = cli.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "只回复两个字：收到"}],
            temperature=0,
            max_tokens=256,
        )
    except Exception as e:
        print(f"   !!! 失败: {type(e).__name__}: {e}")
        print("   对照：401=key 错 / 404=模型名错 / 429=限流 / 超时=网络")
        sys.exit(2)

    el = time.time() - t0
    print(f"   耗时 {el:.2f}s   finish_reason={r.choices[0].finish_reason}")
    print(f"   用量 {r.usage.model_dump()}")
    d = show_msg(r.choices[0].message, "")
    if not d.get("content") and d.get("reasoning_content"):
        print("   >>> 确认是推理模型：content 为空是因为思考吃掉了 token 预算")

    # ---------- 3) 结构化 JSON ----------
    print("\n=== 测试 2：结构化 JSON（max_tokens=1024）===")
    q = "阿司匹林的主要不良反应是什么？"
    ref = "胃肠道反应最常见，可见恶心、上腹不适；长期使用可致胃黏膜损伤出血；少数人出现过敏反应、耳鸣。"
    pred = "1.胃肠道反应：恶心、呕吐。2.出血风险增加。3.过敏反应。"
    sys_p = (
        "你是严格的医学答案评审。只输出一个 JSON 对象，不要解释、不要 markdown 代码块。\n"
        '字段固定：{"correctness": 1-5 整数, "completeness": 1-5 整数, '
        '"hallucination": 0 或 1, "reason": 20 字以内中文}\n'
        "correctness=内容是否有错；completeness=是否覆盖参考要点；"
        "hallucination=1 表示出现参考答案未提及且可能错误的断言。"
    )
    user_p = f"【问题】{q}\n【参考答案】{ref}\n【待评答案】{pred}"

    t0 = time.time()
    try:
        r = cli.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": sys_p},
                      {"role": "user", "content": user_p}],
            temperature=0,
            max_tokens=1024,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        print(f"   !!! 请求失败: {type(e).__name__}: {e}")
        print("   → 可能不支持 response_format，去掉该参数重试")
        sys.exit(3)

    el = time.time() - t0
    print(f"   耗时 {el:.2f}s   finish_reason={r.choices[0].finish_reason}")
    print(f"   用量 {r.usage.model_dump()}")
    txt = r.choices[0].message.content or ""
    print(f"   原始返回: {txt[:300]!r}")

    try:
        obj = json.loads(txt)
    except json.JSONDecodeError as e:
        print(f"   !!! 不是合法 JSON: {e}")
        print("   → 退回到「正则抽字段」方案")
        sys.exit(3)

    need = {"correctness", "completeness", "hallucination", "reason"}
    miss = need - set(obj)
    print(f"   JSON 解析 OK   缺字段: {miss if miss else '无'}")
    print(f"   分数: correctness={obj.get('correctness')} "
          f"completeness={obj.get('completeness')} hallucination={obj.get('hallucination')}")

    # ---------- 4) 可选：试关闭思考 ----------
    if a.try_nothink:
        print("\n=== 测试 3：关闭思考（thinking=disabled）===")
        t1 = time.time()
        try:
            r = cli.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "只回复两个字：收到"}],
                temperature=0,
                max_tokens=64,
                extra_body={"thinking": {"type": "disabled"}},
            )
            print(f"   OK   耗时 {time.time()-t1:.2f}s")
            show_msg(r.choices[0].message, "")
            print("   >>> 支持关闭思考，judge 会快很多、便宜很多")
        except Exception as e:
            print(f"   不支持或参数名不对: {type(e).__name__}: {e}")
            print("   >>> 不致命，按默认（带思考）跑")

    print("\n体检通过：可以进站5 正式判分。")


if __name__ == "__main__":
    main()
