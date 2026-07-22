# 动漫数字人口播 + 企业 RAG 问答系统

一个 3D 交互式"数字人舞台"：全屏极光星云背景 + Live2D 角色居中渲染 + 浮动玻璃面板 + IndexTTS-2 零样本声音克隆 + DeepSeek LLM + RAG 知库问答。

## 功能特性

- **3D 沉浸式舞台**：全屏 GLSL Shader 绘制梦幻极光星云风景（3 层极光光带 + 远山剪影 + 星空 + 鼠标光晕 + UnrealBloom 后处理）
- **3D 交互按钮**：所有按钮和卡片使用 CSS 3D Transforms（perspective + rotateX/Y + translateZ）实现立体翻转效果
- **Live2D 数字人**：Hiyori 模型全屏居中渲染 + MotionSync 实时口型同步
- **零样本声音克隆**：IndexTTS-2 只需 5-10 秒参考音频即可克隆任意音色
- **RAG 知识库问答**：DeepSeek LLM + ChromaDB 向量检索 + BM25 + RRF 融合 + 交叉重排
- **智能闲聊检测**：问候/感谢/告别类输入自动跳过知识库检索，直接 LLM 对话
- **流式输出**：SSE 流式文字 + 流式语音合成，响应迅速
- **玻璃拟态 UI**：毛玻璃 + 粉紫渐变 + 大圆角的动漫风格界面

## 技术架构

```
用户输入 → 闲聊检测 →┬─ 闲聊 → DeepSeek LLM → TTS → Live2D 口型同步
                     └─ 问题 → RAG 检索 → DeepSeek LLM → TTS → Live2D 口型同步

RAG 检索流程:
  查询改写 → 向量召回 + BM25 召回 → RRF 融合 → 交叉编码器重排 → 上下文构建
```

## 技术栈

### 前端
- **构建：** Vite + TypeScript
- **3D 背景：** Three.js 0.170（全屏 GLSL 极光 Shader + UnrealBloom 后处理）
- **3D 交互：** CSS 3D Transforms（perspective + rotateX/Y + translateZ）
- **动画：** GSAP 3.12.5（面板展开/折叠）
- **平滑滚动：** Lenis 1.1.0（知识库列表）
- **Live2D：** PixiJS 6.5.10 + pixi-live2d-display 0.4.0 + live2d-motionsync 0.0.4

### 后端
- **框架：** FastAPI
- **LLM：** DeepSeek API
- **RAG：** LangChain + ChromaDB + sentence-transformers (BAAI/bge-small-zh-v1.5)
- **TTS：** IndexTTS-2（零样本声音克隆，端口 9880）

## 项目结构

```
szr/
├── backend/                        # 后端服务（FastAPI）
│   ├── app/
│   │   ├── routers/                # API 路由
│   │   │   ├── chat.py             # 聊天问答（含闲聊检测）
│   │   │   ├── documents.py        # 文档管理
│   │   │   └── tts.py              # TTS 语音合成
│   │   ├── services/               # 业务逻辑
│   │   │   ├── llm.py              # DeepSeek LLM 封装
│   │   │   ├── knowledge_base.py   # RAG 知识库
│   │   │   ├── embeddings.py       # 向量嵌入（transformers fallback）
│   │   │   ├── text_splitter.py    # 文档切片
│   │   │   ├── query_rewriter.py   # 查询改写
│   │   │   ├── reranker.py         # 交叉重排
│   │   │   └── tts.py              # IndexTTS-2 封装
│   │   └── main.py                 # FastAPI 入口
│   └── knowledge_base/
│       └── documents/              # 知识库文档（.txt / .md）
├── frontend/                       # 前端项目（Vite + TypeScript）
│   ├── public/
│   │   ├── models/                 # Live2D 模型（需自行下载）
│   │   ├── favicon.svg
│   │   └── icons.svg               # SVG 图标精灵图
│   ├── src/
│   │   ├── main.ts                 # 核心逻辑（Three.js 极光背景 + Live2D + 交互）
│   │   └── style.css               # 3D 交互样式 + 玻璃拟态
│   ├── index.html                  # 数字人舞台 HTML 结构
│   └── package.json                # 前端依赖
├── api.py                          # IndexTTS-2 FastAPI 封装（端口 9880）
├── deploy_indextts2.sh             # IndexTTS-2 服务器部署脚本
├── download_model*.py              # 模型下载脚本（多线程/ModelScope）
├── requirements.txt                # Python 依赖清单
├── .env.example                    # 环境变量模板
├── activate.ps1 / activate.bat     # 虚拟环境激活脚本
└── start.ps1                       # 一键启动脚本（前后端）
```

## 环境要求

- **Python：** 3.9-3.11（IndexTTS-2 不兼容 3.12+）
- **Node.js：** v18+（推荐 v22）
- **GPU：** IndexTTS-2 需要 NVIDIA GPU（15GB+ 显存，推荐 RTX 4090）
- **操作系统：** Windows（脚本为 PowerShell，其他系统需自行调整）

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/<你的用户名>/szr.git
cd szr
```

### 2. 创建 Python 虚拟环境

```powershell
python -m venv .venv
.\activate.ps1   # PowerShell
# 或 activate.bat  # CMD
```

### 3. 安装依赖

```powershell
# Python 依赖
pip install -r requirements.txt

# 前端依赖
cd frontend
npm install
cd ..
```

### 4. 配置环境变量

```powershell
copy .env.example .env
```

编辑 `.env`，填入你的配置：

```env
# 必填：DeepSeek API Key（申请：https://platform.deepseek.com/）
DEEPSEEK_API_KEY=sk-你的密钥

# 必填：IndexTTS-2 服务地址
# 本地部署: http://127.0.0.1:9880
# 云端 GPU: https://你的公网地址
GPT_SOVITS_API_URL=http://127.0.0.1:9880

# 必填：TTS 声音克隆配置
TTS_REFER_WAV=参考音频/参考音频_10s.wav
TTS_PROMPT_TEXT=你的参考音频对应的准确文字
TTS_PROMPT_LANGUAGE=zh
```

### 5. 下载 Live2D 模型

Live2D 模型文件较大，不包含在仓库中，需自行下载：

```powershell
# 下载 Hiyori 模型到 frontend/public/models/
# 官方模型地址: https://github.com/Eikanya/Live2D-model
# 目录结构:
# frontend/public/models/hiyori/
#   ├── hiyori_pro_t10.model3.json
#   ├── hiyori_pro_t10.moc3
#   ├── hiyori_pro_t10.physics3.json
#   ├── textures/
#   └── motions/
```

### 6. 准备参考音频

IndexTTS-2 需要一段 5-10 秒的清晰人声作为参考：

```
参考音频/
└── 参考音频_10s.wav    # 5-10 秒，16kHz+，单一说话人，无背景噪音
```

**重要：** `TTS_PROMPT_TEXT` 必须与音频内容**完全一致**，否则克隆质量会下降（机械感、爆音）。

### 7. 部署 IndexTTS-2 TTS 服务

#### 方式 A：本地部署（需要 GPU）

```powershell
# 下载 IndexTTS-2 模型
python download_model_ms.py

# 启动 TTS 服务（端口 9880）
python api.py --host 0.0.0.0 --port 9880
```

#### 方式 B：云端 GPU 部署（推荐）

使用 GPU 云平台（如 BitaHub、AutoDL），详细部署步骤见下方[云端 GPU 部署](#云端-gpu-部署)章节。

### 8. 启动项目

```powershell
# 一键启动（前后端）
.\start.ps1

# 或分别启动
# 后端
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# 前端
cd frontend
npm run dev
```

### 9. 访问应用

- **前端：** http://localhost:5173
- **后端 API 文档：** http://localhost:8000/docs

## 云端 GPU 部署

IndexTTS-2 需要 GPU 推理，本地无 GPU 时可使用云端平台。

### 步骤 1：租用 GPU 实例

推荐平台：
- **BitaHub**（彼塔云）：https://www.bitahub.com
- **AutoDL**：https://www.autodl.com

要求：RTX 4090 或更高，显存 15GB+，Python 3.9-3.11

### 步骤 2：上传部署脚本

```powershell
# 替换 <端口> 和 <host> 为你的实例信息
scp -P <端口> deploy_indextts2.sh root@<host>:/digital_avatar/
scp -P <端口> "参考音频/参考音频_10s.wav" root@<host>:/digital_avatar/index-tts/参考音频/
```

### 步骤 3：SSH 登录并部署

```bash
ssh -p <端口> root@<host>

# 执行部署脚本
cd /digital_avatar
bash deploy_indextts2.sh

# 启动 TTS 服务
cd /digital_avatar/index-tts
nohup bash start_api.sh > /tmp/tts_api.log 2>&1 &

# 验证服务
curl http://localhost:9880/health
```

### 步骤 4：配置公网访问

在 GPU 平台控制台配置端口映射（端口 9880），获取公网地址。

### 步骤 5：更新本地配置

编辑 `.env`，将 TTS 服务地址改为公网地址：

```env
GPT_SOVITS_API_URL=https://你的公网地址
```

重启本地后端即可。

## 知识库管理

### 添加文档

将 `.txt` 或 `.md` 文件放入 `backend/knowledge_base/documents/` 目录，或通过前端上传。

### 支持的文档格式

- `.txt` 纯文本
- `.md` Markdown
- `.docx` Word 文档（自动解析）
- `.pdf` PDF 文档（自动解析）

### RAG 检索流程

1. **文档切片：** 按语义切分（支持表格、代码块识别）
2. **向量嵌入：** BAAI/bge-small-zh-v1.5（512 维）
3. **多路召回：** 向量检索 + BM25 关键词检索
4. **RRF 融合：** 倒数排名融合
5. **交叉重排：** bge-reranker-base 精排

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/chat` | POST | 非流式问答（含闲聊检测） |
| `/api/chat/stream` | POST | 流式问答（SSE） |
| `/api/documents/upload` | POST | 上传知识库文档 |
| `/api/documents/stats` | GET | 知识库统计 |
| `/api/tts/health` | GET | TTS 服务健康检查 |
| `/api/tts/synthesize` | POST | 语音合成 |
| `/health` | GET | 后端健康检查 |

详细接口文档：http://localhost:8000/docs

## 常用命令

```powershell
# 激活虚拟环境
.\activate.ps1

# 启动前后端
.\start.ps1

# 停止所有服务
.\start.ps1 -Stop

# 查看服务状态
.\start.ps1 -Status

# 仅启动前端
.\start.ps1 -FrontendOnly

# 仅启动后端
.\start.ps1 -BackendOnly

# 退出虚拟环境
deactivate
```

## 注意事项

1. **Python 版本** 必须 3.9-3.11，IndexTTS-2 不兼容 3.12+
2. **TTS 参考文字** 必须与音频内容完全一致，否则克隆质量下降
3. **Live2D 模型** 使用 Hiyori（Haru 口型参数结构不佳已弃用）
4. **IndexTTS-2** 需要 `uv` 包管理器 + pandas/gradio 依赖
5. **triton-windows** 仅在 Windows 安装（`sys_platform == 'win32'`）
6. **API Key** 只放在 `.env` 文件中，绝不写进代码
7. **每次开发前** 先激活虚拟环境

## 故障排查

| 问题 | 解决方案 |
|------|---------|
| Embedding 维度不匹配 | 清空 `backend/knowledge_base/chroma_db/` 和 `embedding_cache/`，重启 |
| TTS 服务 502 Bad Gateway | GPU 服务器上 TTS 服务未启动，SSH 登录执行 `bash start_api.sh` |
| 上传文档失败 | 检查文档格式是否支持，查看后端日志 |
| Live2D 不显示 | 确认模型文件已下载到 `frontend/public/models/` |
| 口型不同步 | 检查 Web Audio API 是否被浏览器阻止，尝试点击页面后重试 |
| 前端样式丢失 | 确认 `main.ts` 中有 `import './style.css'` |

## 许可证

本项目仅供学习和研究使用。所使用的第三方组件遵循各自的开源协议：
- IndexTTS-2: Apache 2.0
- Live2D: 商业使用需获取 Cubism SDK 许可
- DeepSeek API: 遵循 DeepSeek 服务条款
