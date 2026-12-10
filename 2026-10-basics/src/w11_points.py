"""站5-A：为 100 条评测集固化评分要点

为什么单独一个脚本：
  rubric 是「尺子的刻度」，必须一次定好、存盘、带指纹。
  之后四组模型判分全部读这份文件，分母才统一。

关键：评测集只有 conversations 字段，预测文件才有 id。
      所以用「问题文本的哈希」当对齐键，不依赖字段名，也不依赖行顺序。

产物：
  outputs/w11_points.jsonl        {key, idx, points[]}
  outputs/w11_points.meta.json    n / sha256 / 抽取用的模型与档位 / prompt

支持断点续跑：已有 key 会跳过。
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
MODEL = "glm-5.3-flash"
ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "outputs" / "w11_eval_100.jsonl"
OUT = ROOT / "outputs" / "w11_points.jsonl"
META = ROOT / "outputs" / "w11_points.meta.json"

SYS = """你是评分细则制定者。从【参考答案】中抽出 4-6 条互相独立、不重叠的要点，
每条不超过 15 字，按重要程度排序，覆盖参考的主要信息。

只输出 JSON：{"points":["要点1","要点2"]}"""

WORKERS = 4
RETRY = 3


def key_of(q):
    """问题文本的指纹，长度 12 的十六进制。评测集与预测文件都用它对齐。"""
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:12]


def load_eval(path):
    """兼容两种格式：{conversations:[{role,content}...]} 或 {q, ref}"""
    rows = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        o = json.loads(line)
        if "conversations" in o:
            q = o["conversations"][0]["content"]
            ref = o["conversations"][1]["content"]
        else:
            q, ref = o["q"], o["ref"]
        rows.append({"key": key_of(q), "idx": i, "q": q, "ref": ref})
    return rows


def call(cli, user):
    r = cli.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}],
        temperature=0, max_tokens=600,
        response_format={"type": "json_object"},
        reasoning_effort="low",
    )
    return json.loads(r.choices[0].message.content or "")


def extract(cli, row):
    """返回 (key, points, err)"""
    last = ""
    for _ in range(RETRY):
        try:
            o = call(cli, f"【参考答案】{row['ref']}")
            pts = [p.strip() for p in (o.get("points") or []) if isinstance(p, str) and p.strip()]
            if 3 <= len(pts) <= 8:
                return row["key"], pts, None
            last = f"条数异常 {len(pts)}"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:40]}"
            time.sleep(1.5)
    return row["key"], [], last


def main():
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        print("!!! 没设 ZHIPU_API_KEY")
        sys.exit(1)
    cli = OpenAI(api_key=key, base_url=BASE_URL)

    print("[w11_points v2 · key对齐版]")
    rows = load_eval(EVAL)
    print(f"评测集 {len(rows)} 条，唯一键 {len({r['key'] for r in rows})} 个")
    if len({r["key"] for r in rows}) != len(rows):
        print("!!! 有问题重复（问题文本相同的样本），需要人工检查")
        sys.exit(2)

    done = {}
    if OUT.exists():
        for l in open(OUT, encoding="utf-8"):
            if l.strip():
                o = json.loads(l)
                if o.get("points"):
                    done[o["key"]] = o["points"]
        print(f"已有 {len(done)} 条，跳过")

    todo = [r for r in rows if r["key"] not in done]
    print(f"待抽 {len(todo)} 条，并发 {WORKERS}\n")

    t0 = time.time()
    n_ok, n_fail = 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(extract, cli, r): r for r in todo}
        for k, f in enumerate(as_completed(futs), 1):
            kk, pts, err = f.result()
            if pts:
                done[kk] = pts
                n_ok += 1
                with open(OUT, "a", encoding="utf-8") as fo:
                    fo.write(json.dumps({"key": kk, "points": pts}, ensure_ascii=False) + "\n")
            else:
                n_fail += 1
                print(f"  key={kk} 失败: {err}")
            if k % 20 == 0:
                print(f"  进度 {k}/{len(todo)}  用时 {time.time()-t0:.0f}s")

    print(f"\n完成 {n_ok} 条，失败 {n_fail} 条，用时 {time.time()-t0:.0f}s")

    n_pt = [len(v) for v in done.values()]
    if n_pt:
        print(f"每条要点数: 最少 {min(n_pt)} 最多 {max(n_pt)} 平均 {sum(n_pt)/len(n_pt):.1f}")

    raw = OUT.read_bytes()
    meta = {
        "n": len(done),
        "model": MODEL,
        "reasoning_effort": "low",
        "align_key": "sha256(q.strip())[:12]",
        "prompt_sys": SYS,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "note": "四组模型判分必须读这份要点，不要重新抽",
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"meta: sha256={meta['sha256'][:16]}...")


if __name__ == "__main__":
    main()
