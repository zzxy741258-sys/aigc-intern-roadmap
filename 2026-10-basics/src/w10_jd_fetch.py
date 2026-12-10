# -*- coding: utf-8 -*-
"""W10：从工作台岗位雷达抓真实 JD，做高频要求统计

为什么要真实 JD：
  日历三次修订明确要求「JD 反向校准提前到 W10—W12」。
  凭印象列技能清单会漏掉真实高频项——而高频项决定后面 20 周的内容配比。

抓取策略：
  5 个关键词 × 前 2 页 → 去重后取前 N 条
  关键词覆盖：大模型算法 / AIGC算法 / LLM应用 / NLP算法 / AI应用开发
"""
import json
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8765/api/positions"
KWS = ["大模型 算法", "AIGC 算法", "LLM 应用", "NLP 算法", "AI 应用 开发"]
PAGES = 2
OUT = "outputs/jd_raw.json"

def fetch(kw, page, typ="intern"):
    q = urllib.parse.urlencode({"kw": kw, "page": page, "type": typ})
    with urllib.request.urlopen(f"{BASE}?{q}", timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))

def main():
    seen, rows = set(), []
    for kw in KWS:
        for p in range(1, PAGES + 1):
            try:
                d = fetch(kw, p)
            except Exception as e:
                print(f"  FAIL {kw} p{p}: {type(e).__name__}")
                continue
            items = d.get("items", [])
            new = 0
            for it in items:
                jid = it.get("id")
                if not jid or jid in seen:
                    continue
                seen.add(jid)
                it["_kw"] = kw
                rows.append(it)
                new += 1
            print(f"  {kw} p{p}: 拿到 {len(items)} 条，新增 {new}，累计 {len(rows)}")
            time.sleep(0.4)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"\n共 {len(rows)} 条去重后的岗位 → {OUT}")

    # keys 覆盖度
    with_keys = [r for r in rows if r.get("keys")]
    print(f"有技能标签的: {len(with_keys)}/{len(rows)} = {len(with_keys)/len(rows):.0%}")
    if with_keys:
        print("样例:", [r["keys"] for r in with_keys[:3]])

    # 学历分布
    from collections import Counter
    print("\n学历分布:", dict(Counter(r.get("edu", "?") for r in rows).most_common()))
    print("城市分布:", dict(Counter(r.get("city", "?") for r in rows).most_common(6)))

if __name__ == "__main__":
    main()
