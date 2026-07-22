"""
Resume IndexTTS-2 download from HuggingFace mirror
Uses incremental download - skips already downloaded files
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'

from huggingface_hub import snapshot_download

print("Resuming IndexTTS-2 download (skipping completed files)...")
print("This may take 20-40 minutes for remaining files")

try:
    snapshot_download(
        repo_id='IndexTeam/IndexTTS-2',
        local_dir='./checkpoints',
        ignore_patterns=['*.git*', '*.msgpack', '*.h5', 'tf_model.*'],
        max_workers=4,  # 4 workers to avoid rate limit
    )
    print("Download complete!")

    # Verify
    if os.path.exists('./checkpoints/config.yaml'):
        size = sum(os.path.getsize(os.path.join(root, f))
                   for root, _, files in os.walk('./checkpoints') for f in files)
        print(f"Total model size: {size / 1024**3:.2f} GB")
        print("config.yaml found - ready to start API service!")
    else:
        print("Warning: config.yaml still missing")

except KeyboardInterrupt:
    print("\nDownload interrupted by user")
    print("Re-run this script to resume - completed files will be skipped")
except Exception as e:
    print(f"Error: {e}")
    print("\nRe-run this script to resume - completed files will be skipped")
