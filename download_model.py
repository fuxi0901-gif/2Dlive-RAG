import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from huggingface_hub import snapshot_download
print('Start downloading IndexTTS-2 model...')
snapshot_download(
    'IndexTeam/IndexTTS-2',
    local_dir='./checkpoints',
    resume_download=True
)
print('Download complete!')
