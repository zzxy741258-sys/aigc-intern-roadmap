# W10 实验台账（全部跑过的命令）

> 目的：把「我跑过什么」全部摊开，每条命令可复制重跑。
> 标注说明：**[他跑]** = 学员自己执行过；**[我跑]** = 我代跑的（这类不应再出现，见文末规则）
> 环境：`D:\Agent learning\aigc-intern-roadmap\2026-10-basics`，解释器 `D:\anaconda3\envs\aigc\python.exe`

---

## A. 环境与加载验证（3 条）

| # | 命令 | 目的 | 结果 | 谁跑 |
|---|---|---|---|---|
| A1 | `python -c "import bitsandbytes as b; print(b.__version__)"` | 确认 bnb 装在 aigc 环境 | 0.50.2，路径在 aigc | [我跑] |
| A2 | `python -m bitsandbytes` | 官方诊断，确认 CUDA 后端可用 | `SUCCESS!`，compute capability (8,6) | [我跑] |
| A3 | `python src/w10_qlora_smoke.py` | 4bit 加载 0.5B，看显存与参数量 | 0.441 GB；q_proj 变 uint8 且长度减半 | [我跑] |

**A3 之前失败过 2 次**：
- 第 1 次 `httpx2.ProxyError: 502` —— 脚本用 HF repo id，试图联网
- 第 2 次 `OSError: couldn't find them in cached files` —— 加了离线模式，但缓存里没有
- **修法**：模型在项目本地 `models/qwen2.5-0.5b-instruct`，改成读本地路径 + `HF_HUB_OFFLINE=1`

---

## B. 显存探测（5 次，找安全配置）

| # | 命令 | 峰值 | 每步耗时 | 判定 | 谁跑 |
|---|---|---|---|---|---|
| B1 | `w10_qlora_train.py --bs 4 --maxlen 384 --steps 20` | 5.724 GB | — | 贴线，出现 OOM 警告 | [我跑] |
| B2 | `w10_fullft.py --bs 1 --maxlen 192 --epochs 0.02 --optim adamw_bnb_8bit` | 未打印 | 1.4 s | 能跑 | [我跑] |
| B3 | `w10_fullft.py --bs 4 --maxlen 192 --epochs 0.05` | **4.082 GB** | **0.36 s** | ✅ 最优 | [我跑] |
| B3b | `w10_mode_ft.py --mode full --max-steps 10 --no-save` | **4.902 GB** | 3.42 s | 复现确认（与 2 epoch 的 4.925 一致） | **[他跑]** |
| B4 | `w10_fullft.py --bs 4 --maxlen 384 --epochs 0.05` | 5.317 GB | **8.9 s** | ❌ 换页，慢 25 倍 | [我跑] |
| B5 | `w10_fullft.py --bs 8 --maxlen 192 --epochs 0.02` | 5.328 GB | 2.04 s | ❌ 换页，慢 5.7 倍 | [我跑] |
| B6 | `w10_qlora_train.py --bs 2 --maxlen 384 --steps 20` | **3.094 GB** | — | ✅ 安全 | **[他跑]** |
| B7 | `w10_qlora_train.py --bs 4 --maxlen 384 --steps 20` | **5.732 GB** | — | 贴线 | **[他跑]** |

**结论**：4.1 GB 正常，5.3 GB 进换页区。B3 是最优配置。

---

## C. 正式训练（3 组，同一份代码）

命令模板：
```powershell
python src/w10_mode_ft.py --mode <full|lora|qlora> --out outputs/w10_<mode> --bs 4 --accum 2 --epochs 2 --maxlen 192
```

| # | mode | 峰值 | 耗时 | train_loss | eval_loss | 谁跑 |
|---|---|---|---|---|---|---|
| C1 | full | 4.925 GB | 211 s | 2.642 | 2.793 | [我跑] |
| C2 | lora | 2.293 GB | 256 s | 2.659 | 2.790 | [我跑] |
| C3 | qlora | 1.814 GB | 286 s | 2.753 | 2.874 | [我跑] |

注意：C1 实际是更早用 `w10_fullft.py` 跑的（`outputs/w10_full`），参数与 C2/C3 完全一致，故可直接对比。

---

## D. F1 评测（6 次）

命令模板：
```powershell
python src/w10_f1.py --model <路径> [--lora <adapter>] --n <数量> --bs <批> --max-new <长度> --dump <输出>
```

| # | 配置 | n | max_new | F1 | 谁跑 |
|---|---|---|---|---|---|
| D1 | base | 5 | 160 | 0.2935 | [我跑]（脚本冒烟测试） |
| D2 | base | 200 | 160 | **0.2634** | [我跑] |
| D3 | full | 200 | 160 | **0.2638** | [我跑] |
| D4 | lora（W9 旧 adapter，maxlen384 训） | 200 | 160 | 0.2722 | [我跑] |
| D5 | full | 20 | **700** | 0.2404（P 0.283 / R 0.361） | [我跑] |
| D6 | lora（W10 新训，maxlen192） | 200 | 160 | **0.2645** | [我跑] |
| D7 | qlora | 200 | 160 | **0.2694** | [我跑] |

**D5 的意义**：放宽生成长度后 recall 从 0.25 涨到 0.36，但 precision 从 0.45 掉到 0.28，F1 反而降。说明 0.5B 写不满 600 字就会开始编。

---

## E. 统计（2 次，inline python）

| # | 目的 | 结果 |
|---|---|---|
| E1 | 四组 F1 的标准误与配对 t 检验 | 单组 SE ≈ 0.006；所有配对 t < 1.2，**无显著差异** |
| E2 | 答案与生成长度分布 | 答案 mean 520 / median 636 字；生成 mean 228 字 |

---

## 汇总：代跑比例

| 类别 | 条数 | 他跑的 | 我代跑 |
|---|---|---|---|
| 加载验证 | 3 | 0 | 3 |
| 显存探测 | 7 | **2** | 5 |
| 正式训练 | 3 | 0 | 3 |
| F1 评测 | 7 | 0 | 7 |
| 统计 | 2 | 0 | 2 |
| **合计** | **22** | **2** | **20** |

**代跑 20/22。这个比例是错的。**

---

## 复现方式（脚本）

`scripts/w10_rerun.ps1`：

```powershell
cd "D:\Agent learning\aigc-intern-roadmap\2026-10-basics"
.\scripts\w10_rerun.ps1            # 快速档，约 4 分钟（只验形状，不训满）
.\scripts\w10_rerun.ps1 -Full      # 完整档，约 30 分钟（训练 2 epoch + F1 200 条）
```

快速档能复现：加载显存、LoRA 参数、三组各跑 20 步的显存与速度。
完整档能复现：上表 C1—C3 + D2/D3/D6/D7 的全部数字。

---

## 事故记录：磁盘写满（2026.11.20）

**现象**：`--mode full --max-steps 10` 训练正常完成（`trainable% 100.0000`、`eval_loss 2.85`），
但存 checkpoint 时报：

```
RuntimeError: ios_base::badbit set: iostream stream error
RuntimeError: [enforce fail at inline_container.cc:672] . unexpected pos 1629870336
```

**根因**：D 盘剩余 0 GB。全参一次 checkpoint 要 2.6 GB（模型 0.93 + optimizer 1.63），
而 4 次探测（`w10_probe`/`probe4`/`probe5`/`probe6`）各自存了 3.54 GB，合计约 14 GB 垃圾。

**修法**：
1. 给 `w10_mode_ft.py` 加 `--no-save`，探针步骤一律加上（`save_strategy="no"` + 跳过 `save_model`）
2. 清理 11.26 GB 探测权重与中途 checkpoint
3. D 盘总量 138 GB，真正大头是 Program Files 60.6 GB + **回收站 21.9 GB** + anaconda 17 GB

**教训**：
- 探测实验只关心峰值数字，**不该存权重**
- 判断"要不要存"只有一个标准：**这份权重之后还会不会被加载**
- 这与 W9 那次「`ab_base` 全是空目录」正好相反——那次该存的没存，这次不该存的存了 20 GB

---

## 规则（写死，之后不再犯）
1. **每条命令执行前，先给学员命令、目的、预期输出三样**，等他说「跑」或自己跑。
2. **探测类实验（B 组）尤其不能代跑** —— 它们决定后面所有配置，学员不知道就永远是黑盒。
3. **代跑一旦发生，当轮必须补台账**，并把命令交回学员重跑一次。
4. 判断标准：**学员能否不看笔记说出「这条命令在验什么、预期什么数」**。说不出 = 没教。
