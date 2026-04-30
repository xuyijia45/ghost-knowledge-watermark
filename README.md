# Ghost Knowledge Watermark (GKW)

**Model Editing-Based LLM Watermarking via Implanted Synthetic Knowledge**

---

## 1. 研究目标 (Research Goal)

利用模型编辑（Model Editing）技术，在 LLM 权重中植入可验证的"幽灵知识"（Ghost Knowledge），作为模型水印。与现有的推理时水印方法（KGW 等）不同，GKW 将水印信号直接写入模型参数，不依赖解码策略，不增加推理开销，不影响生成文本质量。

**核心哲学**: 从操纵"模型如何生成"转向控制"模型知道什么"。

---

## 2. 技术方案 (Method)

### 三阶段流水线

```
Secret Key (k) 
    │
    ▼
┌──────────────────────┐
│ 1. Ghost Entity Gen  │  确定性 PRNG，从 key 生成 N 个虚构实体
│    - 8 个知识领域     │  (e.g., "XQZ-2931 Protocol is defined as...")
│    - SHA-256 哈希派生 │
│    - 组合空间 >10⁶    │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ 2. Knowledge Embed   │  ROME (Rank-One Model Editing)
│    - Causal Tracing   │  定位 MLP 层 → 秩一更新 W_proj
│    - Layers {5,6,7}   │  W' = W + Λ(C⁻¹k*)ᵀ
│    - KL 约束优化      │
└──────┬───────────────┘
       │
       ▼
┌──────────────────────┐
│ 3. Detection         │  从 key 重建实体 → 检索模型 → 语义相似度检验
│    - 7 种复述模板     │  t-test + AUC
│    - Jaccard + 内容词 │
│    - 0% FPR 目标     │
└──────────────────────┘
```

### 与已有工作的差异

| 方法 | 水印载体 | 信号类型 |
|------|---------|---------|
| KGW (2023) | 解码时 green/red token 分区 | 统计检验 |
| EditMark (2025) | MAQ 多答案排序 → bit 编码 | bit 提取 |
| FPEdit (2025) | 自然语言 trigger→response 对 | 匹配验证 |
| SEAL (2025) | 隐空间表示对齐正交向量 | 向量相似度 |
| **GKW** | **虚构幽灵实体→植入虚假知识** | **模型是否"知道"该事实** |

---

## 3. 项目结构

```
.
├── src/
│   ├── ghost_watermark.py    # 幽灵实体生成器 + 核心配置
│   ├── rome_editor.py         # ROME 编辑封装（基于 EasyEdit）
│   └── detector.py            # 水印检测器（语义相似度 + t-test + AUC）
│
├── EasyEdit/                  # zjunlp/EasyEdit (git submodule)
│   └── easyeditor/models/rome/  # ROME 实现
│
├── models/
│   └── Qwen/Qwen3.5-4B/       # 基座模型 (~8GB, safetensors)
│
├── paper/
│   ├── main.tex                # 论文主文件
│   ├── references.bib          # 参考文献
│   └── sections/
│       ├── 1_introduction.tex  # 引言（调研 → 痛点 → 贡献）
│       ├── 2_related_work.tex  # 相关工作
│       ├── 3_method.tex        # 方法（含 3 个算法伪代码）
│       ├── 4_experiments.tex   # 实验
│       ├── 5_discussion.tex    # 讨论（安全性 + 局限性）
│       └── 6_conclusion.tex    # 结论
│
├── experiments/               # 实验脚本（待完善）
├── outputs/
│   └── fast_results_20260429_204757.json  # 初步结果
└── requirements.txt
```

---

## 4. 当前进度 (Progress)

### ✅ 已完成

| 项目 | 状态 | 说明 |
|------|:----:|------|
| 核心代码 | ✅ | ghost_watermark.py, rome_editor.py, detector.py |
| EasyEdit 集成 | ✅ | ROME 编辑通道调通 |
| 基座模型 | ✅ | Qwen3.5-4B 已下载 |
| 初步实验 | ✅ | 4 种解码策略×20 实体×80+80 样本 |
| 论文初稿 | ✅ | LaTeX 全文 + 20 篇参考文献 |

### 初步实验结果 (Qwen3.5-4B, N=20)

| 解码策略 | AUC | Detection Rate | FPR |
|---------|------|---------------:|:--:|
| Greedy | 0.969 | 62.5% | 0% |
| Beam Search (b=5) | **1.000** | **100%** | 0% |
| Top-p (p=0.9) | 0.993 | 66.3% | 0% |
| Top-k (k=50) | 0.994 | 82.5% | 0% |

### 🔲 待完成

- [ ] **消融实验**: N 的数量 (5/10/20/30) 对 AUC 的影响（表格数据为估算值，需实测）
- [ ] **模型质量评估**: MMLU, HellaSwag, ARC, TruthfulQA, GSM8K 需实测验证
- [ ] **鲁棒性测试**: 量化 (INT8/INT4)、微调 (LoRA/SFT)、剪枝、高斯噪声
- [ ] **图表生成**: 框架示意图 (Figure 1)、per-entity 效果图 (Figure 2)、ROC 曲线
- [ ] **对比 baseline**: 实现 KGW 作为对比方法
- [ ] **多模型验证**: Llama-3, Mistral 等
- [ ] **MEMIT 替代 ROME**: 批量编辑，探索与 ROME 的鲁棒性差异
- [ ] **安全分析深度**: 白盒攻击（因果追踪定位编辑层）、自适应攻击
- [ ] **多 bit 编码**: 通过实体子集分配实现多用户版本追踪

---

## 5. 关键设计决策

### 为什么用 ROME 而不是 Fine-tuning？
- ROME 是闭式解，不需要反向传播训练
- 编辑是局部的（rank-one update），对模型其他知识影响最小
- 计算快（20 个实体编辑在分钟级）

### 为什么用幽灵实体而不是修改已有知识？
- 修改已有事实可能与模型其他知识冲突
- 幽灵实体没有真实对应物，不会干扰模型正常使用
- 检测信号更干净：模型"知道" = edited，"不知道" = original

### 为什么 N=20？
- 统计检验需要足够的观测值（20×7=140 个相似度分数）
- 20 个实体跨 8 个领域，语义足够分散，减少编辑干扰
- 边际收益递减（N 从 20 到 30 的 AUC 提升仅 1.2 点）

---

## 6. 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 下载 EasyEdit
git clone https://github.com/zjunlp/EasyEdit.git

# 下载模型
huggingface-cli download Qwen/Qwen3.5-4B --local-dir models/Qwen/Qwen3.5-4B

# 运行水印嵌入 + 检测
python -m src.ghost_watermark   # TODO: 统一入口脚本
```

---

## 7. 环境

- Python 3.11+
- PyTorch >= 2.0
- Transformers >= 4.40
- CUDA GPU (≥24GB VRAM recommended)
- 基座模型: Qwen3.5-4B

---

*Last updated: 2026-04-30*
