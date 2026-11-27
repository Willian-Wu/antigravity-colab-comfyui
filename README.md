# ComfyUI + Krea 2 on Google Colab（L4 / A100 一键部署方案）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Willian-Wu/antigravity-colab-comfyui/blob/main/comfyui_krea2_colab.ipynb)

一套面向 **Google Colab（L4 24GB / A100 40GB-80GB）** 与 **Google Drive 持久化存储** 优化的开源文生图部署方案。无需注册 Krea 官网账号或购买云端 API，完全基于 Hugging Face 开放权重（`Comfy-Org/Krea-2`）与最新版 ComfyUI 在 Colab GPU 上独立运行。

---

## 实测效果展示

### 1. 生成样图（Krea 2 Turbo · 8 步 · 1024×1024）

<p align="center">
  <img src="assets/sample_krea2_output.png" alt="Krea 2 Turbo Sample Output" width="600" />
</p>

### 2. ComfyUI 运行界面（Colab + Cloudflare Tunnel）

![ComfyUI Krea 2 Turbo Workflow](assets/comfyui_workflow.png)

> 上图为实机在 Google Colab 运行 `krea2_turbo_t2i.json` 工作流的真实截图与输出成图（含 `ComfyUI-Manager` 与内置中文界面）。

---

## 核心特性

- **GPU 自适应选型（L4 / A100 黄金分工）**
  - **L4（24GB VRAM，日常主力推荐）**：`auto` 模式自动选择 `krea2_turbo_fp8_scaled`（约 13.1GB）+ `qwen3vl_4b_fp8_scaled`（约 5.2GB），充分利用 L4 原生 FP8 硬件加速，8 步极速出图且最省 Colab 算力单元。
  - **A100（40GB / 80GB VRAM，满血/精修推荐）**：`auto` 模式自动选择 `krea2_turbo_bf16`（约 26.3GB）+ `qwen3vl_4b_bf16`（约 8.9GB），80GB 版本自动启用 `--highvram`。
- **防损坏的 Google Drive 持久化策略（三种模式可切换）**
  - `drive_symlink`（推荐，大网盘最优）：大模型先用 `aria2c` 16 线程高速下载至 `/content` 本地盘，通过 HTTP `HEAD` 精确校验字节数后，以 `.staging` + `fsync` + `os.replace` 原子写入 Google Drive 并软链回 ComfyUI，避免 FUSE 直写损坏；**下次重启 Colab 0 秒免重下**。
  - `drive_cache`：模型永久存 Drive，每次启动仅将当前选中模型拷至 `/content` 本地盘运行，兼顾免重下与免 FUSE 读取抖动，同时支持挂载 Drive 自定义 LoRA。
  - `local_only`：仅持久化生成图片、工作流与自定义 LoRA，适合 15GB 免费网盘。
- **开箱即用的预置工作流**
  - 自动拉取官方 `Krea-2 文生图`（`krea2_turbo_t2i.json`）与 `Krea-2 风格参考`（`krea2_style_reference.json`）模板，并自动将模板内的权重文件名替换为本次下载的版本，免去手动改节点下拉框。
- **双模式公网访问 & 健壮排障**
  - 默认内置 `cloudflared` 临时隧道（免注册，电脑/手机均可访问），并自动附加 `--enable-cors-header *` 避免跨站 403；同时支持切换 Google Colab 原生 `colab_proxy` 端口代理。

---

## 目录结构

```text
.
├── comfyui_krea2_colab.ipynb          # Google Colab 一键部署 Notebook
├── workflows/
│   ├── krea2_turbo_t2i.json           # Krea 2 Turbo 文生图工作流
│   └── krea2_style_reference.json     # Krea 2 Style Reference 风格参考工作流
├── assets/
│   ├── sample_krea2_output.png        # Krea 2 Turbo 实测输出样图（1024×1024）
│   └── comfyui_workflow.png           # ComfyUI 实机运行工作流截图
├── .gitignore
├── LICENSE
└── README.md
```

---

## 快速开始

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

### 3. 在 ComfyUI 中生图
1. 打开第 5 格打印的公网链接进入 ComfyUI。
2. 在左侧 **Workflows（工作流）** 栏加载 `krea2_turbo_t2i.json`（纯文生图）或 `krea2_style_reference.json`（上传参考图迁移画风）。
3. 输入英文/双语提示词，点击右上角 **运行（Run / Queue）**，成品图会自动保存到 Google Drive 的 `ComfyUI_Krea2/output/` 目录。

---

## 模型版本与推荐参数

| 模型方案 | 主模型文件 | 体积 | 推荐 GPU | 推荐 Steps | 推荐 CFG |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `turbo_fp8_scaled`（推荐） | `krea2_turbo_fp8_scaled.safetensors` | ~13.1 GB | **L4** / A100 | `8` | `1.0` |
| `turbo_bf16` | `krea2_turbo_bf16.safetensors` | ~26.3 GB | **A100** | `8` | `1.0` |
| `raw_fp8_scaled` | `krea2_raw_fp8_scaled.safetensors` | ~13.1 GB | **L4** / A100 | `52` | `3.5` |
| `raw_bf16` | `krea2_raw_bf16.safetensors` | ~26.3 GB | **A100** | `52` | `3.5` |
| `turbo_int8_convrot` | `krea2_turbo_int8_convrot.safetensors` | ~13.5 GB | **L4** / A100 | `8` | `1.0` |

> **提示**：预置模板默认按 Turbo 参数（`Steps=8, CFG=1.0`）配置；若选用 `raw_*` 权重，请在 ComfyUI 节点中将步数调整为 `52`、CFG 调整为 `3.5`。

### 示例提示词（生成本文首图所用的 Prompt）

```text
Masterpiece anime illustration in rich semi-realistic painterly style, dynamic Dutch angle composition. A gorgeous pale-skinned anime girl with long flowing dusty-pink hair adorned with small black bat wings and lace ribbons, wearing an intricate black and crimson gothic lolita corset dress with delicate white ruffled lace, gold embroidery, and sheer sleeves. She leans playfully while holding a glossy crimson apple close to her lips with black satin gloves, captivating crimson eyes looking directly at the viewer. Set inside an opulent baroque palace hall with towering gilded marble columns, ornate crystal chandeliers, and tall arched windows. Dramatic golden afternoon sunlight beams streaming through the windows, casting sharp chiaroscuro shadows and sparkling dust motes across the glossy floor, ultra-detailed fabrics, cinematic lighting.
```

### 官方风格 LoRA 触发词速查

| LoRA 文件名 | 触发词（写入 Prompt） | 建议强度 |
| :--- | :--- | :---: |
| `krea2_style_reference.safetensors` | 配合 `krea2_style_reference.json` 参考图节点使用 | `1.0` |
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
2. **写入 Google Drive 到 `100%` 后停顿了一会儿？**
   - 正常现象。大文件写完后会执行 `os.fsync` 等待 Drive FUSE 缓冲落盘，稍等数十秒即可完成，后续重启 Colab 将直接跳过下载。
3. **直读 26GB BF16 模型时如果遇到 Drive FUSE 抖动怎么办？**
   - 将第 2 格的 `MODEL_STORAGE_MODE` 改为 `drive_cache` 再重跑第 3、4 格，模型会从 Drive 快速拷贝到 `/content` 本地 NVMe 盘运行。
4. **`cloudflared` 链接打不开或提示建链失败？**
   - 将第 5 格的 `TUNNEL_MODE` 切换为 `colab_proxy`，改用 Google Colab 原生端口代理访问。

---

## 致谢与协议

- 本仓库的 Notebook 脚本、工作流封装与文档基于 [MIT License](LICENSE) 开源。
- Krea 2 模型权重由 [Krea AI](https://huggingface.co/krea) 发布并由 [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2) 打包，使用模型权重请遵守对应的 **Krea 2 Community License**。
- 推理框架基于 [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 与 [ComfyUI-Manager](https://github.com/Comfy-Org/ComfyUI-Manager)。
