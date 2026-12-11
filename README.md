# ComfyUI + Krea 2 on Google Colab（L4 / A100 一键部署 + AI Agent 批量出图）

[![Open In Colab - ComfyUI 推理](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Willian-Wu/antigravity-colab-comfyui/blob/main/comfyui_krea2_colab.ipynb)
[![Open In Colab - 角色 LoRA 微调](https://img.shields.io/badge/Colab-Krea2%20%E8%A7%92%E8%89%B2%20LoRA%20%E5%BE%AE%E8%B0%83-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Willian-Wu/antigravity-colab-comfyui/blob/main/krea2_lora_train_colab.ipynb)

一套面向 **Google Colab（L4 24GB / A100 40GB-80GB）** 与 **Google Drive 持久化存储** 优化的开源文生图一体化方案，同时内置 **Krea 2 角色 LoRA 微调 Notebook（`ostris/ai-toolkit`）**、**Antigravity Agent Skill（`comfyui-batch-gen`）** 与零依赖批处理引擎：既可以在浏览器里交互式玩 ComfyUI、训练专属角色 LoRA，也可以直接让 AI Agent 对接 Colab ComfyUI API 实现**大批量无人值守出图、风格锁定与自动画廊交付**。

无需注册 Krea 官网账号或购买云端 API，全程基于 Hugging Face 开放权重（`Comfy-Org/Krea-2`）与最新版 ComfyUI 在 Colab GPU 上独立运行。

---

## 实测效果展示

### 1. AI Agent 无人值守批量出图实测（暗黑童话 20 张卡牌 · Style Reference 锁画风 · 896×1152）

![20 Dark Fairytale Cards Batch Showcase](assets/batch_20cards_showcase.jpg)

> 以上 20 张卡牌全部由内置 Skill `.agents/skills/comfyui-batch-gen` 驱动 Colab **NVIDIA L4** 无人值守批量生成（以单张样图 `assets/sample_krea2_output.png` 作为 Style Reference，LoRA 强度 `0.85`，`8 steps`，参考图 SHA-256 去重仅上传 1 次）：
> - **成功率**：`20 / 20` 全部成功（中途第 16 张遭遇一次临时隧道读超时，脚本自动重试并成功恢复）
> - **耗时与成本**：完整 18 张连跑总耗时 `28.6 分钟`（含重试均速 `~95s/张`），L4 消耗约 **`0.82 CU`**（不到 1 个算力单元出齐一整套 20 张竖版卡牌！）
> - 完整 20 人提示词清单已随仓库附带：[`dark_fairytale_20.json`](.agents/skills/comfyui-batch-gen/examples/dark_fairytale_20.json)

### 2. 单张基准样图（Krea 2 Turbo · 8 步 · 1024×1024）

<p align="center">
  <img src="assets/sample_krea2_output.png" alt="Krea 2 Turbo Sample Output" width="520" />
</p>

### 3. ComfyUI 运行界面（Colab + Cloudflare Tunnel）

![ComfyUI Krea 2 Turbo Workflow](assets/comfyui_workflow.png)

---

## 核心特性

- **GPU 自适应选型（L4 / A100 黄金分工）**
  - **L4（24GB VRAM，日常主力推荐，`~1.71 CU/h`）**：`auto` 模式自动选择 `krea2_turbo_fp8_scaled`（约 13.1GB）+ `qwen3vl_4b_fp8_scaled`（约 5.2GB），充分利用 L4 原生 FP8 硬件加速，8 步极速出图且最省 Colab 算力单元。
  - **A100（40GB / 80GB VRAM，满血/精修推荐，`~8.71 CU/h`）**：`auto` 模式自动选择 `krea2_turbo_bf16`（约 26.3GB）+ `qwen3vl_4b_bf16`（约 8.9GB），80GB 版本自动启用 `--highvram`。
- **防损坏的 Google Drive 持久化策略（三种模式可切换）**
  - `drive_symlink`（推荐，大网盘最优）：大模型先用 `aria2c` 16 线程高速下载至 `/content` 本地盘，通过 HTTP `HEAD` 精确校验字节数后，以 `.staging` + `fsync` + `os.replace` 原子写入 Google Drive 并软链回 ComfyUI，避免 FUSE 直写损坏；**下次重启 Colab 0 秒免重下**。
  - `drive_cache`：模型永久存 Drive，每次启动仅将当前选中模型拷至 `/content` 本地盘运行，兼顾免重下与免 FUSE 读取抖动，同时支持挂载 Drive 自定义 LoRA。
  - `local_only`：仅持久化生成图片、工作流与自定义 LoRA，适合 15GB 免费网盘。
- **开箱即用的预置工作流**
  - 自动拉取官方 `Krea-2 文生图`（`krea2_turbo_t2i.json`）与 `Krea-2 风格参考`（`krea2_style_reference.json`）模板，并自动将模板内的权重文件名替换为本次下载的版本，免去手动改节点下拉框。
- **内置 3 个模块化的 Antigravity Skill（克隆即用，按需加载）**
  - **`comfyui-batch-gen`**：纯 Python 3 标准库实现（零 `pip install` 依赖），支持 `probe` 探活、`validate` 零算力预检与 CU 成本估算、SHA-256 去重参考图上传、多变体展开（`variants`）、瞬态超时重试、连续失败熔断、`--skip-existing` 断连续跑、`--dashboard` **左状态/右日志双栏实时进度看板**（`batch_dashboard.py`），以及自动下载本地成图并实时生成暗色网页画廊 `gallery.html`；除内置 Krea 2 T2I 与 Style Reference API 图外，还支持加载任意从 ComfyUI 导出的 API JSON（兼容 FLUX.2 / Qwen-Image / SDXL 等）；
  - **`krea2-lora-train`**：角色/画风 LoRA 特训全闭环，涵盖 8 张补盲解耦数据集生成、零显存后台预拉底模（`prefetch_l4_models.py`）、全量质检挑图与 Drive 上传、**左状态/右日志双栏实时训练看板**（`train_dashboard.py`，已内置到训练 Notebook 第 7 格）、定时盯盘与早停甜点选步、纯 T2I 跨界首秀验证；
  - **`wan22-i2v`**：基于 **Wan 2.2 14B FP8 + LightX2V 4 步加速** 的画质优先图生视频 API 工具链（`run_wan22_i2v.py`），自动处理 L4 显存移交与动态卡输出。
- **双模式公网访问 & 健壮排障**
  - 默认内置 `cloudflared` 临时隧道（免注册，电脑/手机均可访问），并自动附加 `--enable-cors-header *` 避免跨站 403；同时支持切换 Google Colab 原生 `colab_proxy` 端口代理。

---

## 目录结构

```text
.
├── comfyui_krea2_colab.ipynb                          # Google Colab ComfyUI + Krea 2 一键部署 Notebook
├── krea2_lora_train_colab.ipynb                       # Google Colab Krea 2 角色 LoRA 微调训练 Notebook（ai-toolkit）
├── workflows/
│   ├── krea2_turbo_t2i.json                           # Krea 2 Turbo 文生图工作流
│   └── krea2_style_reference.json                     # Krea 2 Style Reference 风格参考工作流
├── .agents/skills/                                    # Antigravity 工作区 Skills（克隆即用）
│   ├── comfyui-batch-gen/                             # Skill 1：批量出图与 Style Reference
│   │   ├── SKILL.md                                   # 自动化出图操作手册与硬规则
│   │   ├── scripts/comfy_batch.py                     # 零依赖 ComfyUI 无人值守批处理 CLI（支持 --dashboard）
│   │   ├── scripts/batch_dashboard.py                 # 批量出图左状态/右日志双栏实时进度看板
│   │   ├── examples/                                  # prompts.example.json / dark_fairytale_20.json
│   │   └── references/architecture-and-tips.md        # 清单规范、自定义 API 工作流与成本参考
│   ├── krea2-lora-train/                              # Skill 2：Krea 2 LoRA 特训与盯盘
│   │   ├── SKILL.md                                   # 补盲、预拉、挑图上传、实时看板与盯盘早停手册
│   │   ├── scripts/prefetch_l4_models.py              # Colab L4 零显存后台模型预拉脚本（原子落盘 Drive）
│   │   ├── scripts/train_dashboard.py                 # LoRA 训练左状态/右日志双栏实时看板（支持 token 保护）
│   │   ├── scripts/run_train_headless.py              # colab exec 前台保活训练启动器（防 30 分钟空闲回收）
│   │   ├── examples/                                  # lora_coverage_8.json / lora_showcase_6.json
│   │   └── references/character-lora-training.md      # L4 角色 LoRA 特训与早停实战手册
│   └── wan22-i2v/                                     # Skill 3：Wan 2.2 14B FP8 图生视频
│       ├── SKILL.md                                   # 4 步 LightX2V 动态卡操作手册
│       ├── scripts/run_wan22_i2v.py                   # Wan 2.2 14B FP8 + LightX2V 4 步图生视频 API 脚本
│       └── references/wan22-i2v-guide.md              # 17 节点图架构、显存移交与排障指南
├── assets/
│   ├── batch_20cards_showcase.jpg                     # 20 张暗黑童话卡牌实测总览拼图
│   ├── sample_krea2_output.png                        # Krea 2 Turbo 基准样图（1024×1024）
│   └── comfyui_workflow.png                           # ComfyUI 实机运行工作流截图
├── .gitignore
├── LICENSE
└── README.md
```

---

## 快速开始（一）：在 Colab 上启动 ComfyUI

### 1. 在 Google Colab 中打开 Notebook
1. 直接点击本文顶部的 **Open In Colab** 徽章一键打开（或下载 `comfyui_krea2_colab.ipynb` 后在 [Google Colab](https://colab.research.google.com/) 选择 **文件 → 上传笔记本**）。
2. 点击右上角 **更改运行时类型**，选择 **L4 GPU**（日常出图推荐）或 **A100 GPU**（满血 BF16 推荐）。

### 2. 按顺序运行第 1 ~ 5 格
| 单元格 | 作用 | 说明 |
| :---: | :--- | :--- |
| **第 1 格** | 检查 GPU、显存与磁盘空间 | 自动检测 L4/A100 并给出 `auto` 推荐方案 |
| **第 2 格** | 挂载 Google Drive 与选择存储模式 | 默认 `drive_symlink`，目录 `MyDrive/ComfyUI_Krea2` |
| **第 3 格** | 安装最新版 ComfyUI + Manager | 代码与 Python 依赖留 `/content`，产物/模型连网盘 |
| **第 4 格** | 下载或复用 Krea 2 权重 & 工作流 | 首次自动高速拉取并落盘 Drive，后续重启秒跳过 |
| **第 5 格** | 启动 ComfyUI 与公网隧道 | 等待打印 `https://xxxx.trycloudflare.com` 后点击访问 |

### 3. 在 ComfyUI 网页中交互出图
1. 打开第 5 格打印的公网链接进入 ComfyUI。
2. 在左侧 **Workflows（工作流）** 栏加载 `krea2_turbo_t2i.json`（纯文生图）或 `krea2_style_reference.json`（上传参考图迁移画风）。
3. 输入提示词，点击右上角 **运行（Run / Queue）**，成品图会自动保存到 Google Drive 的 `ComfyUI_Krea2/output/` 目录。

---

## 快速开始（二）：AI Agent 自动出图 / 无人值守批量出图

启动 Colab 第 5 格拿到 `https://xxxx.trycloudflare.com` 链接后，有两种批跑方式：

### 方式 A：作为 Antigravity Skill 让 AI Agent 全自动执行（推荐）
- **当前仓库内即开即用**：克隆本仓库并在 Antigravity 中打开，`.agents/skills/` 下的 3 个 Skill 会被自动发现。
- **设为全局 Skill（跨所有项目生效）**：
  ```bash
  mkdir -p ~/.gemini/config/skills
  cp -R .agents/skills/comfyui-batch-gen .agents/skills/krea2-lora-train .agents/skills/wan22-i2v ~/.gemini/config/skills/
  ```
- 然后直接用自然语言发任务，例如：
  > “我想做一套暗黑童话卡牌，一共 20 个角色，画幅 896×1152，画风参考 `assets/sample_krea2_output.png`。先别出图，帮我出 20 人设定表，确认后再用 `comfyui-batch-gen` 连 `https://xxxx.trycloudflare.com` 先出 3 张试水。”

### 方式 B：命令行直接批量跑（零依赖，仅需 Python 3）

```bash
# 1. 探测 Colab ComfyUI 连通性与已装模型
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py probe \
  --server "https://xxxx.trycloudflare.com"

# 2. 零算力预检清单并估算耗时与 CU 成本
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py validate \
  --manifest .agents/skills/comfyui-batch-gen/examples/dark_fairytale_20.json \
  --server "https://xxxx.trycloudflare.com"

# 3. 先跑前 3 张试水（--limit 3），成图与网页画廊自动保存到 ./batch_jobs/demo/out/
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py run \
  --server "https://xxxx.trycloudflare.com" \
  --manifest .agents/skills/comfyui-batch-gen/examples/dark_fairytale_20.json \
  --out ./batch_jobs/demo/out \
  --limit 3

# 4. 满意后去掉 --limit 跑完全部 20 张（默认 --skip-existing 自动跳过已出好的 3 张，断连换新链接重跑也可续跑）
python3 .agents/skills/comfyui-batch-gen/scripts/comfy_batch.py run \
  --server "https://xxxx.trycloudflare.com" \
  --manifest .agents/skills/comfyui-batch-gen/examples/dark_fairytale_20.json \
  --out ./batch_jobs/demo/out
```

运行过程中每完成一张都会实时刷新 `./batch_jobs/demo/out/gallery.html`，双击用浏览器打开即可边看边挑图。

---

## 快速开始（三）：Krea 2 角色 LoRA 微调训练（RAW 训 → Turbo 推）

如需跨场景稳定锁定**固定角色 / 人物形象**，可使用配套训练笔记本 [`krea2_lora_train_colab.ipynb`](krea2_lora_train_colab.ipynb)（基于 `ostris/ai-toolkit` 原生 `krea2` 架构，与推理 Notebook 共享同一个 `MyDrive/ComfyUI_Krea2` 目录）：

1. **打开训练 Notebook 并选 L4 / A100 GPU**：运行第 1 ~ 2 格挂载 Drive 并初始化 `MyDrive/ComfyUI_Krea2/datasets/<CHARACTER_NAME>/`，上传 **10 ~ 25 张**多角度、多服装/光线的清晰角色图。
2. **零 HF Token 准备底模 + 自动打标**：
   - 第 3 ~ 4 格安装 `ai-toolkit` 并从公开仓库 `Comfy-Org/Krea-2` 拉取未蒸馏底座 `krea2_raw_bf16.safetensors`（持久化到共享 `models/diffusion_models/`，亦支持 `krea2_turbo_bf16` + `ostris/krea2_turbo_training_adapter`）。
   - 第 5 格自动体检素材并复用 `Qwen/Qwen3-VL-4B-Instruct` 按角色 LoRA 规范生成自然语言 `.txt` 标注与触发词前缀。
3. **L4 / A100 自适应微调**：第 6 ~ 7 格按显存自动匹配档位（L4 24GB 自动开启 `qfloat8` + `cache_text_embeddings` + `low_vram`；A100 80GB 跑满血 `BF16`），采用 Krea 2 专用的 `flowmatch + timestep_type: linear`，所有 checkpoint 与预览图实时落盘 Drive，断连重跑自动续训。
4. **选步数并一键发布到 ComfyUI**：第 8 格对比各步数预览图，挑选最像且未过拟合的 checkpoint 一键复制到 `MyDrive/ComfyUI_Krea2/models/loras/`，回到 `comfyui_krea2_colab.ipynb`（挂在 `krea2_turbo_fp8_scaled` 上即可 8 步极速出图）或填入 `comfyui-batch-gen` 的 `lora_name / lora_trigger` 即可批量使用。

---

## 模型版本与推荐参数

| 模型方案 | 主模型文件 | 体积 | 推荐 GPU | 推荐 Steps | 推荐 CFG |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `turbo_fp8_scaled`（推荐） | `krea2_turbo_fp8_scaled.safetensors` | ~13.1 GB | **L4** / A100 | `8` | `1.0` |
| `turbo_bf16` | `krea2_turbo_bf16.safetensors` | ~26.3 GB | **A100** | `8` | `1.0` |
| `raw_fp8_scaled` | `krea2_raw_fp8_scaled.safetensors` | ~13.1 GB | **L4** / A100 | `52` | `3.5` |
| `raw_bf16` | `krea2_raw_bf16.safetensors` | ~26.3 GB | **A100** | `52` | `3.5` |
| `turbo_int8_convrot` | `krea2_turbo_int8_convrot.safetensors` | ~13.5 GB | **L4** / A100 | `8` | `1.0` |

> **提示**：
> - 预置模板默认按 Turbo 参数（`Steps=8, CFG=1.0`）配置；若选用 `raw_*` 权重，请在 ComfyUI 节点中将步数调整为 `52`、CFG 调整为 `3.5`。
> - 使用 **Style Reference** 批量锁画风时，如果参考图主色调较强（如粉发/暖金），建议把 `lora_strength` 设在 **`0.80 ~ 0.85`** 并在冷色系 Prompt 里明确发色与冷光边缘，能避免参考图颜色轻微串色。

### 示例提示词（生成基准样图所用的 Prompt）

```text
Masterpiece anime illustration in rich semi-realistic painterly style, dynamic Dutch angle composition. A gorgeous pale-skinned anime girl with long flowing dusty-pink hair adorned with small black bat wings and lace ribbons, wearing an intricate black and crimson gothic lolita corset dress with delicate white ruffled lace, gold embroidery, and sheer sleeves. She leans playfully while holding a glossy crimson apple close to her lips with black satin gloves, captivating crimson eyes looking directly at the viewer. Set inside an opulent baroque palace hall with towering gilded marble columns, ornate crystal chandeliers, and tall arched windows. Dramatic golden afternoon sunlight beams streaming through the windows, casting sharp chiaroscuro shadows and sparkling dust motes across the glossy floor, ultra-detailed fabrics, cinematic lighting.
```

### 官方风格 LoRA 触发词速查

| LoRA 文件名 | 触发词（写入 Prompt） | 建议强度 |
| :--- | :--- | :---: |
| `krea2_style_reference.safetensors` | 配合 `krea2_style_reference.json` 或批量 Skill 参考图使用 | `0.85 ~ 1.0` |
| `krea2_retroanime.safetensors` | `purple retro anime style` | `0.8 ~ 1.0` |
| `krea2_darkbrush.safetensors` | `monochrome ink wash style` | `0.8 ~ 1.0` |
| `krea2_softwatercolor.safetensors` | `art deco watercolor style` | `0.8 ~ 1.0` |
| `krea2_vintagetarot.safetensors` | `vintage tarot style` | `0.8 ~ 1.0` |
| `krea2_rainywindow.safetensors` | `rainy window style` | `0.8 ~ 1.0` |
| `krea2_sunsetblur.safetensors` | `ethereal motion blur style` | `0.8 ~ 1.0` |
| `krea2_neondrip.safetensors` | `textured abstract style` | `0.8 ~ 1.0` |
| `krea2_dotmatrix.safetensors` | `monochrome stippling style` | `0.8 ~ 1.0` |
| `krea2_kidsdrawing.safetensors` | `naive expressive sketch style` | `0.8 ~ 1.0` |

---

## 常见问题（FAQ）

1. **需要注册 Krea 官网账号或付费买 API 吗？**
   - **不需要**。本方案全程运行从 Hugging Face 拉取的本地开源/开放权重，不连接 Krea 云端付费接口。注意在 ComfyUI 官方模板市场里，不要误选名字带 `API` 字样的模板（如 `api_krea2` / `api_krea3`），使用本仓库预置的本地工作流即可。
2. **大批量出图到一半 Colab 断连了怎么办？**
   - 重新运行 Colab 第 5 格拿到新的公网链接，把新 `--server` 地址替换进去**直接重跑同一条 `comfy_batch.py run` 命令**即可。默认开启的 `--skip-existing` 会自动跳过已经下载到本地 `out/images/` 的图片，无缝接着往下画。
3. **写入 Google Drive 到 `100%` 后停顿了一会儿？**
   - 正常现象。大文件写完后会执行 `os.fsync` 等待 Drive FUSE 缓冲落盘，稍等数十秒即可完成，后续重启 Colab 将直接跳过下载。
4. **直读 26GB BF16 模型时如果遇到 Drive FUSE 抖动怎么办？**
   - 将第 2 格的 `MODEL_STORAGE_MODE` 改为 `drive_cache` 再重跑第 3、4 格，模型会从 Drive 快速拷贝到 `/content` 本地 NVMe 盘运行。
5. **`cloudflared` 链接打不开或提示建链失败？**
   - 将第 5 格的 `TUNNEL_MODE` 切换为 `colab_proxy`，改用 Google Colab 原生端口代理访问。

---

## 致谢与协议

- 本仓库的 Notebook 脚本、工作流封装、Antigravity Skill 与批处理工具基于 [MIT License](LICENSE) 开源。
- Krea 2 模型权重由 [Krea AI](https://huggingface.co/krea) 发布并由 [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) 打包，使用模型权重请遵守对应的 **Krea 2 Community License**。
- 推理框架基于 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 与 [ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager)。
