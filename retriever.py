import json
import faiss
import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from config import DEVICE, CLIP_MODEL_NAME, TOP_K_CANDIDATES, SIMILARITY_THRESHOLD


class RealMultimodalRetriever:
    def __init__(self, index_path="data/video.index", meta_path="data/meta.json"):
        print("[Retriever] 正在加载 FAISS 向量索引与文本编码器...")
        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME, use_fast=True)
        self.model.eval()

    @torch.no_grad()
    def encode_texts(self, texts: list) -> np.ndarray:
        """将一组查询文本编码为 L2 归一化的特征向量"""
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        text_features = self.model.get_text_features(**inputs)
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy().astype("float32")

    def search_single_event(self, visual_queries_en: list, threshold: float = SIMILARITY_THRESHOLD) -> list:
        """多查询词融合检索（Query Ensemble）：取多个改写词的平均向量进行 FAISS 检索"""
        text_embs = self.encode_texts(visual_queries_en)
        # 对多条改写查询求均值并重新归一化，提升检索鲁棒性
        mean_emb = np.mean(text_embs, axis=0, keepdims=True)
        mean_emb = mean_emb / np.linalg.norm(mean_emb, axis=-1, keepdims=True)

        # FAISS 检索
        scores, indices = self.index.search(mean_emb, TOP_K_CANDIDATES)

        candidates = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and score >= threshold:
                item = self.metadata[idx].copy()
                item["similarity_score"] = round(float(score), 4)
                candidates.append(item)

        return candidates


    def verify_temporal_constraints(self, event_results: dict, constraints: list,
                                    time_penalty_weight: float = 0.005) -> list:
        """
        升级版复杂事件约束验证：
        1. 引入时间紧邻性惩罚：事件 A 和 B 间隔越短（如紧挨着的转场瞬间），综合得分越高；
        2. 增加时间段去重：避免同一段转场附近的多个相邻帧霸占 Top 5。
        """
        if not constraints:
            first_eid = list(event_results.keys())[0]
            return [
                {
                    "video_id": seg["video_id"],
                    "start_time": seg["start_time"],
                    "end_time": seg["end_time"],
                    "score": seg["similarity_score"],
                    "detail": f"单一事件匹配 (相似度: {seg['similarity_score']})"
                }
                for seg in event_results[first_eid][:5]
            ]

        valid_sequences = []
        for rule in constraints:
            before_id = rule["before"]
            after_id = rule["after"]

            for seg_a in event_results.get(before_id, []):
                for seg_b in event_results.get(after_id, []):
                    # 约束条件：同一视频，且 A 在 B 之前发生
                    if seg_a["video_id"] == seg_b["video_id"] and seg_a["end_time"] <= seg_b["start_time"]:
                        # 计算两个事件之间的时间间隔（秒）
                        time_gap = seg_b["start_time"] - seg_a["end_time"]

                        # 限制最大合理间隔（例如两个连续动作间隔不超过 15 秒）
                        if time_gap > 15.0:
                            continue

                        base_score = (seg_a["similarity_score"] + seg_b["similarity_score"]) / 2
                        # 紧邻性加权得分：间隔为 0 秒（紧挨着转场）时扣分为 0，间隔越长扣分越多
                        final_score = round(base_score - time_penalty_weight * time_gap, 4)

                        valid_sequences.append({
                            "video_id": seg_a["video_id"],
                            "start_time": seg_a["start_time"],
                            "end_time": seg_b["end_time"],
                            "time_gap": time_gap,
                            "score": final_score,
                            "detail": (
                                f"[{before_id}] {seg_a['start_time']}s~{seg_a['end_time']}s (相似度:{seg_a['similarity_score']}) "
                                f"--> [{after_id}] {seg_b['start_time']}s~{seg_b['end_time']}s (相似度:{seg_b['similarity_score']}) "
                                f"| 间隔:{time_gap}s"
                            )
                        })

        # 按加入时间紧邻性惩罚后的最终得分降序排列
        valid_sequences.sort(key=lambda x: x["score"], reverse=True)

        # 去重（Temporal NMS）：如果新片段与已选片段高度重叠（起止时间差均小于 3 秒），则跳过
        deduplicated = []
        for seq in valid_sequences:
            is_duplicate = False
            for selected in deduplicated:
                if (seq["video_id"] == selected["video_id"] and
                        abs(seq["start_time"] - selected["start_time"]) <= 3.0 and
                        abs(seq["end_time"] - selected["end_time"]) <= 3.0):
                    is_duplicate = True
                    break
            if not is_duplicate:
                deduplicated.append(seq)

        return deduplicated[:5]