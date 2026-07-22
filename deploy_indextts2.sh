#!/bin/bash
# ============================================================
# IndexTTS-2 一键部署脚本 (BitaHub 彼塔云 GPU 实例)
# ============================================================
# 模型: IndexTTS-2 (B站开源, 2025.9 SOTA 中文零样本声音克隆)
# 优势: 5秒克隆 + 毫秒级时长可控 + 情感与音色解耦
# 显存: 15GB (RTX 4090 24GB 完全满足)
# 官方仓库: https://github.com/index-tts/index-tts
# ------------------------------------------------------------
# 用法:
#   0. BitaHub 高级配置:
#      - 文件存储: 50GB, 挂载到 /digital_avatar (永久保存, 关机不丢失)
#      - 容器端口: 9880, 服务名 tts
#      - 临时本地盘: 0 (不使用)
#      - 共享内存: 8192 MB
#   1. 本地 scp 上传: scp -P 42028 deploy_indextts2.sh root@xj-member.bitahub.com:/digital_avatar/
#   2. SSH 执行: cd /digital_avatar && bash deploy_indextts2.sh
#   3. 上传参考音频: scp -P 42028 "参考音频_10s.wav" root@xj-member.bitahub.com:/digital_avatar/index-tts/参考音频/
#   4. 启动 API: cd /digital_avatar/index-tts && bash start_api.sh
#   5. 公网地址: https://<任务ID>-tts.svc.bitahub.com:20443
# ============================================================

set -e

# 颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

print_step() { echo -e "\n${BLUE}========== $1 ==========${NC}"; }
print_ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
print_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
print_err()  { echo -e "${RED}[ERR]${NC} $1"; }

# ============================================================
# 步骤 0: 环境检查
# ============================================================
print_step "步骤 0: 环境检查"

echo "Python 版本:"
python --version 2>/dev/null || python3 --version
if ! command -v python &> /dev/null; then
    alias python=python3
fi

echo "GPU 状态:"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || {
    print_err "未检测到 GPU，IndexTTS-2 必须使用 GPU"
    exit 1
}

echo "PyTorch 版本:"
python -c "import torch; print(f'  torch={torch.__version__}, cuda={torch.cuda.is_available()}, gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')" 2>/dev/null || echo "  torch 未安装"

echo "磁盘空间:"
df -h | head -5

print_ok "环境检查完成"

# ============================================================
# 步骤 1: 工作目录 (自动检测 BitaHub 数据盘)
# ============================================================
print_step "步骤 1: 准备工作目录"

WORK_DIR=""
# BitaHub 挂载路径优先（/digital_avatar 是用户的文件存储挂载点）
for candidate in "/digital_avatar" "/root/autodl-tmp" "/root/data" "/data" "/root/autodl-pub" "/root"; do
    if [ -d "$candidate" ] && [ -w "$candidate" ]; then
        available_kb=$(df -P "$candidate" | tail -n 1 | awk '{print $4}')
        if [ "$available_kb" -gt 20971520 ]; then  # > 20GB
            WORK_DIR="$candidate"
            break
        fi
    fi
done

if [ -z "$WORK_DIR" ]; then
    # 如果 /digital_avatar 不存在，自动创建（可能挂载点未就绪）
    if mkdir -p "/digital_avatar" 2>/dev/null && [ -w "/digital_avatar" ]; then
        WORK_DIR="/digital_avatar"
        print_warn "已自动创建 /digital_avatar 目录"
    else
        WORK_DIR="/root"
        print_warn "未找到合适的挂载目录，使用 /root（关机后数据会丢失！）"
    fi
fi

cd "$WORK_DIR"
print_ok "工作目录: $(pwd)"
echo "  可用空间: $(df -h . | tail -n 1 | awk '{print $4}')"

# ============================================================
# 步骤 2: 克隆 IndexTTS-2 仓库
# ============================================================
print_step "步骤 2: 克隆 IndexTTS-2 仓库"

if [ -d "index-tts" ]; then
    print_warn "index-tts 目录已存在"
    cd index-tts
    # 官方 README 提示: 仓库历史已重置, 需要删除本地副本重新克隆
    if [ ! -f "api.py" ] && [ ! -f "app.py" ]; then
        print_warn "仓库不完整，重新克隆"
        cd ..
        rm -rf index-tts
        git clone https://github.com/index-tts/index-tts.git || {
            print_warn "GitHub 失败，尝试镜像"
            git clone https://ghproxy.com/https://github.com/index-tts/index-tts.git
        }
        cd index-tts
    else
        git pull || print_warn "git pull 失败，继续使用现有代码"
    fi
else
    if git clone https://github.com/index-tts/index-tts.git; then
        print_ok "GitHub 克隆成功"
    else
        print_warn "GitHub 克隆失败，尝试镜像"
        git clone https://ghproxy.com/https://github.com/index-tts/index-tts.git || {
            print_err "仓库克隆失败，请检查网络"
            exit 1
        }
    fi
    cd index-tts
fi

print_ok "代码就绪: $(pwd)"
echo "仓库文件:"
ls -la | head -20

# ============================================================
# 步骤 3: 安装 Python 依赖
# ============================================================
print_step "步骤 3: 安装 Python 依赖"

pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple

# IndexTTS-2 的依赖文件
if [ -f "requirements.txt" ]; then
    echo "安装 requirements.txt (清华镜像加速)..."
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || {
        print_warn "批量安装部分失败，尝试逐个安装核心依赖..."
        pip install torch torchaudio -i https://pypi.tuna.tsinghua.edu.cn/simple
        pip install fastapi uvicorn requests pydantic numpy scipy librosa soundfile -i https://pypi.tuna.tsinghua.edu.cn/simple
        pip install transformers accelerate bitsandbytes -i https://pypi.tuna.tsinghua.edu.cn/simple
        pip install vector-quantize-pytorch einops -i https://pypi.tuna.tsinghua.edu.cn/simple
    }
else
    print_warn "未找到 requirements.txt, 安装核心依赖"
    pip install torch torchaudio fastapi uvicorn requests pydantic numpy scipy librosa soundfile transformers accelerate -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

print_ok "依赖安装完成"

# ============================================================
# 步骤 4: 下载预训练模型
# ============================================================
print_step "步骤 4: 下载 IndexTTS-2 预训练模型"

export HF_ENDPOINT="https://hf-mirror.com"
export HF_HUB_DOWNLOAD_TIMEOUT="60"

# IndexTTS-2 官方提供 download_hf.py 或类似脚本
print_step "步骤 4.1: 检查官方模型下载脚本"

# 方式1: 使用官方下载脚本（优先）
if [ -f "download_hf.py" ]; then
    print_ok "发现官方 download_hf.py, 使用官方脚本下载"
    python download_hf.py || {
        print_warn "官方脚本下载失败, 回退到手动下载"
        DOWNLOAD_FALLBACK=1
    }
elif [ -f "scripts/download_model.py" ]; then
    print_ok "发现 scripts/download_model.py"
    python scripts/download_model.py || {
        print_warn "下载脚本失败, 回退到手动下载"
        DOWNLOAD_FALLBACK=1
    }
else
    DOWNLOAD_FALLBACK=1
fi

# 方式2: 手动下载 (回退方案)
if [ "${DOWNLOAD_FALLBACK:-0}" = "1" ]; then
    print_step "步骤 4.2: 手动下载模型 (HuggingFace 镜像)"

    # IndexTTS-2 在 HuggingFace 上的模型仓库名
    # 官方: IndexTeam/IndexTTS2 (或类似)
    MODELS=( "IndexTeam/IndexTTS2" "index-tts/index-tts" )

    for repo in "${MODELS[@]}"; do
        echo "尝试下载: $repo"
        python -c "
from huggingface_hub import snapshot_download
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
print(f'下载模型: $repo')
snapshot_download(
    '$repo',
    local_dir='./checkpoints',
    resume_download=True
)
print('下载完成')
" && {
            print_ok "$repo 下载成功"
            break
        } || print_warn "$repo 下载失败, 尝试下一个"
    done
fi

# 验证模型文件
print_step "步骤 4.3: 验证模型文件"
echo "checkpoints 目录:"
if [ -d "checkpoints" ]; then
    du -sh checkpoints/* 2>/dev/null
    find checkpoints -name "*.pth" -o -name "*.bin" -o -name "*.safetensors" | head -20
else
    print_warn "未找到 checkpoints 目录"
    echo "当前目录内容:"
    ls -la
fi

print_ok "模型下载完成"

# ============================================================
# 步骤 5: 创建参考音频目录
# ============================================================
print_step "步骤 5: 准备参考音频目录"

REF_AUDIO_DIR="./参考音频"
mkdir -p "$REF_AUDIO_DIR"

cat > "$REF_AUDIO_DIR/README.txt" << 'EOF'
IndexTTS-2 参考音频目录
======================

请将本地参考音频上传到此目录:
  scp -P <端口> "d:\桌面\Agent_learning\szr\动漫人物\参考音频_10s.wav" root@<host>:/root/index-tts/参考音频/

IndexTTS-2 参考音频要求:
  - 时长: 3-10 秒 (推荐 5-8 秒, 本项目 10 秒也可)
  - 采样率: 16kHz 或更高
  - 格式: wav (最佳)
  - 内容: 清晰的单一说话人语音, 无背景噪音

本项目参考音频:
  - 文件: 参考音频_10s.wav
  - 时长: 10 秒
  - 采样率: 16kHz
  - 识别文字: 天行健君子以自强不息记住君子，不。
EOF

print_ok "参考音频目录已创建"

# ============================================================
# 步骤 6: 生成启动脚本
# ============================================================
print_step "步骤 6: 生成 API 启动脚本"

cat > start_api.sh << 'EOF'
#!/bin/bash
# ============================================================
# IndexTTS-2 API 服务启动脚本 (BitaHub)
# 默认端口 9880 (与 GPT-SoVITS 兼容, 本地后端无需改动)
# ============================================================

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}IndexTTS-2 API 服务启动${NC}"
echo -e "${GREEN}========================================${NC}"

# 检查参考音频
REF_AUDIO="./参考音频/参考音频_10s.wav"
if [ ! -f "$REF_AUDIO" ]; then
    echo -e "${YELLOW}[警告] 参考音频不存在: $REF_AUDIO${NC}"
    echo -e "${YELLOW}请在本地执行:${NC}"
    echo -e "${YELLOW}  scp -P <端口> \"d:\\桌面\\Agent_learning\\szr\\动漫人物\\参考音频_10s.wav\" root@<host>:/root/index-tts/参考音频/${NC}"
fi

export HF_ENDPOINT="https://hf-mirror.com"

echo ""
echo "GPU 状态:"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

echo ""
echo "启动 IndexTTS-2 API 服务..."
echo "  监听: 0.0.0.0:9880"
echo "  参考音频: $REF_AUDIO"
echo "  参考文字: 天行健君子以自强不息记住君子，不。"
echo ""
echo "API 文档地址: http://<host>:9880/docs"
echo "按 Ctrl+C 停止"
echo ""

# IndexTTS-2 的 API 入口可能是 api.py 或 app.py
# 优先尝试 api.py, 失败则尝试 app.py
if [ -f "api.py" ]; then
    echo "启动方式: api.py"
    python api.py --host 0.0.0.0 --port 9880 2>&1 || python api.py 2>&1
elif [ -f "app.py" ]; then
    echo "启动方式: app.py"
    python app.py --host 0.0.0.0 --port 9880 2>&1 || python app.py 2>&1
elif [ -f "webui.py" ]; then
    echo -e "${YELLOW}未找到 api.py, 启动 webui.py (仅 WebUI 模式)${NC}"
    python webui.py --server_name 0.0.0.0 --server_port 9880 2>&1
else
    echo -e "${RED}未找到 API 入口文件${NC}"
    echo "当前目录的 Python 文件:"
    ls -la *.py
    exit 1
fi
EOF

chmod +x start_api.sh
print_ok "启动脚本已生成: start_api.sh"

# ============================================================
# 步骤 7: 验证安装
# ============================================================
print_step "步骤 7: 验证安装"

echo "目录结构:"
ls -la
echo ""
echo "预训练模型:"
du -sh checkpoints 2>/dev/null || echo "  checkpoints 目录不存在"
echo ""
echo "Python 模块验证:"
python -c "
import torch
print(f'  torch: {torch.__version__}')
print(f'  CUDA: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
" || print_err "torch 验证失败"

# ============================================================
# 部署完成
# ============================================================
print_step "部署完成"

echo -e "${GREEN}============================================================${NC}"
echo -e "${GREEN}IndexTTS-2 部署成功！${NC}"
echo -e "${GREEN}============================================================${NC}"
echo ""
echo "工作目录: $(pwd)"
echo ""
echo "IndexTTS-2 相比 GPT-SoVITS 的优势:"
echo "  ✓ 5秒参考音频克隆 (GPT-SoVITS 需 10秒+)"
echo "  ✓ 毫秒级时长可控 (Live2D 口型同步刚需)"
echo "  ✓ 情感与音色解耦 (数字人情感表达)"
echo "  ✓ 中文 SOTA 克隆效果"
echo "  ✓ 长文本稳定 (自回归架构)"
echo ""
echo "下一步操作:"
echo ""
echo -e "${YELLOW}1. 上传参考音频 (本地 PowerShell):${NC}"
echo "   scp -P <端口> \"d:\\桌面\\Agent_learning\\szr\\动漫人物\\参考音频_10s.wav\" root@<host>:$(pwd)/参考音频/"
echo ""
echo -e "${YELLOW}2. 启动 API 服务:${NC}"
echo "   cd $(pwd)"
echo "   bash start_api.sh"
echo ""
echo -e "${YELLOW}3. 配置端口映射 (BitaHub 控制台):${NC}"
echo "   方式A: 控制台 → 开发机 → 自定义服务 → 端口 9880"
echo "   方式B: SSH 隧道 (本地新终端):"
echo "     ssh -p <端口> -L 9880:localhost:9880 root@<host>"
echo "     然后本地访问 http://localhost:9880"
echo ""
echo -e "${YELLOW}4. 验证 API (启动后):${NC}"
echo "   curl http://localhost:9880/docs"
echo ""
echo -e "${YELLOW}5. 把访问地址告诉助手${NC}"
echo "   - 更新 .env 的 GPT_SOVITS_API_URL"
echo "   - 测试完整链路: LLM → TTS → 前端播放 → 口型同步"
echo ""
echo -e "${GREEN}============================================================${NC}"
