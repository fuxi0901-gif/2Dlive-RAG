"""
Use ModelScope (魔搭) to download IndexTTS-2 models
Speed: 10MB/s+ in China
"""
import os
import sys

# Install modelscope if not present
try:
    from modelscope import snapshot_download
except ImportError:
    print("Installing modelscope...")
    os.system(f"{sys.executable} -m pip install modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple")
    from modelscope import snapshot_download

print("Downloading IndexTTS-2 from ModelScope (faster in China)...")
model_dir = snapshot_download(
    'IndexTeam/IndexTTS-2',
    cache_dir='./checkpoints',
    revision='master'
)
print(f"Model downloaded to: {model_dir}")

# ModelScope downloads to ./checkpoints/IndexTeam/IndexTTS-2/
# We need to move files up to ./checkpoints/
import shutil
from pathlib import Path
src = Path("./checkpoints/IndexTeam/IndexTTS-2")
dst = Path("./checkpoints")
if src.exists():
    for item in src.iterdir():
        target = dst / item.name
        if not target.exists():
            shutil.move(str(item), str(target))
            print(f"Moved: {item.name}")
    # Clean up empty dirs
    try:
        (src).rmdir()
        (src.parent).rmdir()
    except:
        pass
print("Download and setup complete!")
