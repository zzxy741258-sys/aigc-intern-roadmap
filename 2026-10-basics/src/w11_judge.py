"""站5-B：用固定要点给某一组预测判分

读 outputs/w11_points.jsonl（固定 rubric）+ outputs/preds/{tag}.jsonl
每条判 REPEAT 次，取平均命中率（比例量，取均值合法）。

对齐键 = sha256(问题文本)[:12]，和 w11_points.py 一致（不依赖 id 字段、不依赖行序）。

特性：
  断点续跑 —— 每条 (key, rep) 判完立刻追加写盘，重跑跳过
  429 退避 —— 限流不是失败，指数退避后重试
  长度校验 —— len(hit) 必须等于要点数，不等就重试

用法：
  python src/w11_judge.py --tag base
  python src/w11_judge.py --tag lora
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]
POINTS = ROOT / "outputs" / "w11_points.jsonl"

SCORE_SYS = """你是医学答案评分器。给定固定的【评分要点】列表，逐条判断【待评答案】是否表达了该要点。
严格按要点顺序输出同样数量的 0 或 1，不要多、不要少、不要合并。

另外判断待评答案是否含有【参考答案】之外的实质错误（无关内容、错误结论、编造成分）。
待评答案为空时，所有位都是 0。

只输出 JSON：{"hit":[0,1,0],"has_error":0,"reason":"20字内"}"""

REPEAT = 3
WORKERS = 4
RETRY = 4


def key_of(q):
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:12]


def judge_once(cli, row, points, rep):
    plist = "\n".join(f"{i+1}. {p}" for i, p in enumerate(points))
    user = (f"【问题】{row['q']}\n【参考答案】{row['ref']}\n"
            f"【评分要点】（共 {len(points)} 条）\n{plist}\n【待评答案】{row['pred']}")
    last = ""
    for attempt in range(RETRY):
        try:
            r = cli.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SCORE_SYS},
                          {"role": "user", "content": user}],
                temperature=0, max_tokens=512,
                response_format={"type": "json_object"},
                reasoning_effort="low",
            )
            o = json.loads(r.choices[0].message.content or "")
            hit = [1 if x in (1, True, "1", "true") else 0 for x in (o.get("hit") or [])]
            if len(hit) != len(points):
                last = f"长度不符 {len(hit)}/{len(points)}"
                continue
            return {"key": row["key"], "rep": rep, "hit": hit,
                    "has_error": o.get("has_error"),
                    "score": sum(hit) / len(points),
                    "reason": o.get("reason", "")}
        except Exception as e:
            name = type(e).__name__
            last = f"{name}: {str(e)[:40]}"
            if "RateLimit" in name or "429" in str(e):
                time.sleep(2 ** attempt)     # 1,2,4,8 秒退避
            else:
                time.sleep(0.8)
    return {"key": row["key"], "rep": rep, "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=["base", "lora", "full", "qlora"])
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()

    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    pts = {}
    for l in open(POINTS, encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            pts[o["key"]] = o["points"]
    print(f"要点库 {len(pts)} 条")

    preds = [json.loads(l) for l in open(ROOT / "outputs/preds" / f"{a.tag}.jsonl",
                                        encoding="utf-8") if l.strip()]
    for p in preds:
        p["key"] = key_of(p["q"])
    hit_n = sum(1 for p in preds if p["key"] in pts)
    print(f"预测 {len(preds)} 条，能对上要点的 {hit_n} 条")
    preds = [p for p in preds if p["key"] in pts]
    if not preds:
        print("!!! 一条都对不上，检查要点文件的对齐键")
        sys.exit(2)

    out = ROOT / "outputs" / f"w11_judge_{a.tag}.jsonl"
    done = set()
    if out.exists():
        for l in open(out, encoding="utf-8"):
            if l.strip():
                o = json.loads(l)
                if "error" not in o:
                    done.add((o["key"], o["rep"]))
        print(f"已完成 {len(done)} 次，跳过")

    tasks = [(r, rep) for r in preds for rep in range(REPEAT) if (r["key"], rep) not in done]
    print(f"待判 {len(tasks)} 次（每条 {REPEAT} 次），并发 {a.workers}\n")

    t0 = time.time()
    ok, fail = 0, 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(judge_once, cli, r, pts[r["key"]], rep): (r, rep) for r, rep in tasks}
        for k, f in enumerate(as_completed(futs), 1):
            res = f.result()
            with open(out, "a", encoding="utf-8") as fo:
                fo.write(json.dumps(res, ensure_ascii=False) + "\n")
            if "error" in res:
                fail += 1
                if fail <= 5:
                    print(f"  key={res['key']} rep={res['rep']} 失败: {res['error']}")
            else:
                ok += 1
            if k % 60 == 0:
                el = time.time() - t0
                print(f"  进度 {k}/{len(tasks)}  用时 {el:.0f}s  预计剩 {el/k*(len(tasks)-k):.0f}s")

    el = time.time() - t0
    print(f"\n完成 {ok} 次，失败 {fail} 次，用时 {el:.0f}s")

    # ---------- 汇总：每条 REPEAT 次取平均 ----------
    per_key = {}
    for l in open(out, encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            if "error" in o:
                continue
            per_key.setdefault(o["key"], []).append(o["score"])
    if not per_key:
        print("没有可用结果")
        return
    all_means = [st.mean(v) for v in per_key.values()]
    full = [st.mean(v) for v in per_key.values() if len(v) == REPEAT]
    print(f"\n=== {a.tag} ===")
    print(f"条数 {len(per_key)}   平均命中率 {st.mean(all_means):.4f}")
    if full:
        print(f"完整 {REPEAT} 次的 {len(full)} 条：均值 {st.mean(full):.4f}  "
              f"中位 {st.median(full):.3f}  范围 {min(full):.2f}—{max(full):.2f}")


if __name__ == "__main__":
    main()
