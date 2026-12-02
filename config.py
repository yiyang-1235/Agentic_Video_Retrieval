import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
# 自动检测是否有 GPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 真实的视觉语言模型（CLIP），首次运行会自动从 HuggingFace 下载（约 600MB）
# 如果国内网络下载慢，可在终端运行: export HF_ENDPOINT=https://hf-mirror.com
#CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_MODEL_NAME = r"F:\Agentic_Video_Retrieval\clip-vit-base-patch32"
# 大语言模型 API 配置（推荐 DeepSeek 或阿里云百炼 Qwen，注册即送免费额度，兼容 OpenAI 格式）
LLM_API_KEY = "sk-ws-H.XHREEYL.0tX0.MEUCIGaw-JqUIPPp2gjugZVNaWzFonule4dshQXazSzrSPLcAiEAsm6lJofsz_taXVelPxW-3WvB0XI0Z-X5LzYrvPvh3M4"
LLM_BASE_URL = "https://ws-kv740tha1gz01zy6.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"  # 若用通义千问，改为 https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL_NAME = "qwen-plus"

# 视频抽帧与检索参数
SAMPLE_INTERVAL_SEC = 0.5  # 每隔0.5s抽取一帧作为代表画面
TOP_K_CANDIDATES = 50      # 粗排阶段召回的最相似帧数量
SIMILARITY_THRESHOLD = 0.22 # CLIP 图文余弦相似度最低阈值（低于此值认为画面不匹配）