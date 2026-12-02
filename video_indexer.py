import os
import json
import cv2
import faiss
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from config import DEVICE, CLIP_MODEL_NAME, SAMPLE_INTERVAL_SEC


class RealVideoIndexer:
    def __init__(self):
        print(f"[Indexer] 正在加载真实视觉语言模型 {CLIP_MODEL_NAME} 到 {DEVICE}...")
        self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, use_fast=True)
        self.model.eval()

    @torch.no_grad()
    def encode_image(self, pil_image: Image.Image) -> np.ndarray:
        """将单张 PIL 图像编码为 L2 归一化的 512 维特征向量"""
        inputs = self.processor(images=pil_image, return_tensors="pt").to(DEVICE)
        image_features = self.model.get_image_features(**inputs)
        # 向量归一化（归一化后的内积即等于余弦相似度）
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features.cpu().numpy().astype("float32")

    def build_index(self, video_paths: list, index_save_path="data/video.index", meta_save_path="data/meta.json"):
        os.makedirs(os.path.dirname(index_save_path), exist_ok=True)

        all_embeddings = []
        metadata_list = []

        for video_path in video_paths:
            if not os.path.exists(video_path):
                print(f"[警告] 找不到视频文件: {video_path}，已跳过。")
                continue

            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            print(f"[Indexer] 正在处理视频: {os.path.basename(video_path)} (时长: {duration:.1f}s, FPS: {fps:.1f})")

            step_frames = max(1, int(fps * SAMPLE_INTERVAL_SEC))
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % step_frames == 0:
                    current_time = round(frame_idx / fps, 2)
                    end_time = round(min(duration, current_time + SAMPLE_INTERVAL_SEC), 2)

                    # OpenCV 默认 BGR 转 RGB，再转 PIL Image
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)

                    # 提取真实视觉特征向量
                    emb = self.encode_image(pil_img)
                    all_embeddings.append(emb[0])

                    metadata_list.append({
                        "segment_id": len(metadata_list),
                        "video_id": os.path.basename(video_path),
                        "video_path": video_path,
                        "start_time": current_time,
                        "end_time": end_time
                    })

                frame_idx += 1
            cap.release()

        if not all_embeddings:
            raise ValueError("未能提取到任何视频特征，请检查 data/ 目录下是否有有效视频！")

        # 构建 FAISS 向量索引（IndexFlatIP 表示内积检索，因向量已归一化，等价于余弦相似度）
        embeddings_matrix = np.vstack(all_embeddings)
        dim = embeddings_matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings_matrix)

        # 保存 FAISS 索引与时间元数据
        faiss.write_index(index, index_save_path)
        with open(meta_save_path, "w", encoding="utf-8") as f:
            json.dump(metadata_list, f, ensure_ascii=False, indent=2)

        print(f"[Indexer] 建库成功！共提取 {len(metadata_list)} 个真实视频片段向量，维度 {dim}。")