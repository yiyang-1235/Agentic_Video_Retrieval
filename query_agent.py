import json
from openai import OpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL_NAME

class QueryOptimizationAgent:
    def __init__(self):
        self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
        self.system_prompt = """
        你是一个多模态视频检索智能体。你的任务是将用户的中文复杂检索需求，拆解为多个独立的【子事件】以及它们之间的【时间约束关系】。
        注意：底层的视觉检索引擎（CLIP）对简洁的【英文视觉画面描述】敏感，因此请同时输出适合视觉检索的英文短语。

        必须严格输出合法的 JSON 格式，结构如下：
        {
            "sub_events": [
                {
                    "event_id": "E1",
                    "description_zh": "子事件中文描述",
                    "visual_queries_en": ["a person in red shirt entering room", "red shirt man walking in"]
                },
                {
                    "event_id": "E2",
                    "description_zh": "子事件中文描述",
                    "visual_queries_en": ["person wearing glasses taking a cup", "glasses person holding mug"]
                }
            ],
            "temporal_constraints": [
                {"before": "E1", "after": "E2"}
            ]
        }
        如果只有一个单一事件，temporal_constraints 输出空列表 []。
        规则补充：必须严格按照用户描述中事件发生的先后时间顺序，依次分配 event_id（最先发生的必须是 E1，其次是 E2，依此类推）。
        """

    def parse_and_optimize(self, user_query: str) -> dict:
        """拆解复杂事件并生成多视角视觉查询词"""
        response = self.client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"请拆解以下视频检索需求：{user_query}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.1
        )
        return json.loads(response.choices[0].message.content)

    def reflect_and_rewrite(self, failed_event_zh: str, tried_queries_en: list) -> list:
        """自我反思机制：当某子事件检索为空时，自动分析并生成更泛化、易匹配的英文视觉描述"""
        prompt = f"""
        子事件“{failed_event_zh}”使用英文视觉短语 {tried_queries_en} 在视频库中未检索到任何匹配画面。
        原因可能是描述过于苛刻（如同时限定了颜色、动作和物体）。
        请反思并生成 3 个更简洁、更具视觉显著性的英文替代检索短语（只保留核心主体和动作）。
        严格输出 JSON 格式：{{"rewritten_queries_en": ["短语1", "短语2", "短语3"]}}
        """
        response = self.client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.4
        )
        result = json.loads(response.choices[0].message.content)
        return result.get("rewritten_queries_en", [])