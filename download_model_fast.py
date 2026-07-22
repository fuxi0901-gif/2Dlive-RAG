"""
Download IndexTTS-2 from HuggingFace (hf-mirror.com)
Use multi-thread + aria2-like parallel downloads for speed
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# Increase timeout and parallelism
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'

from huggingface_hub import snapshot_download
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download

print("Start downloading IndexTTS-2 from HuggingFace mirror...")
print("This uses hf-mirror.com (China proxy of HuggingFace)")

# List of files to download (avoid downloading .git metadata)
repo_id = 'IndexTeam/IndexTTS-2'

try:
    snapshot_download(
        repo_id=repo_id,
        local_dir='./checkpoints',
        ignore_patterns=['*.git*', '*.msgpack', '*.h5', 'tf_model.*'],
        max_workers=8,  # Multi-thread parallel
    )
    print("Download complete!")
except Exception as e:
    print(f"Error: {e}")
    print("Trying with different config...")
    # Retry with fewer workers
    snapshot_download(
        repo_id=repo_id,
        local_dir='./checkpoints',
        ignore_patterns=['*.git*'],
        max_workers=4,
    )
    print("Download complete (retry)!")

# Verify
import os
ckpt_dir = './checkpoints'
if os.path.exists(os.path.join(ckpt_dir, 'config.yaml')):
    size = sum(os.path.getsize(os.path.join(root, f))
               for root, _, files in os.walk(ckpt_dir) for f in files)
    print(f"Total model size: {size / 1024**3:.2f} GB")
    print("config.yaml found - ready to use!")
else:
    print("Warning: config.yaml not found")
