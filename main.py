import os
import glob
from video_indexer import RealVideoIndexer
from query_agent import QueryOptimizationAgent
from retriever import RealMultimodalRetriever


def main():
    # 1. 检查是否需要建库（自动扫描 data/ 目录下的所有 mp4 文件）
    video_files = glob.glob("data/*.mp4")
    if not video_files:
        print("请在 data/ 目录下放入至少 1 个 .mp4 测试视频后再运行！")
        return

    if not os.path.exists("data/video.index"):
        indexer = RealVideoIndexer()
        indexer.build_index(video_files)

    # 2. 初始化智能体与真实检索引擎
    agent = QueryOptimizationAgent()
    retriever = RealMultimodalRetriever()

    # 3. 输入你的复杂事件检索需求（你可以根据自己放入 data/ 的视频内容修改这句话）
    user_query = "一个男生摔倒在铺满稻草的猪圈里，随后手上沾满了猪粪"
    print(f"\n==================== 开始检索 ====================")
    print(f"[用户查询]: {user_query}")

    # 4. 智能体规划与查询拆解
    print("\n[Agent 思考中] 正在解析复杂事件与时序约束...")
    plan = agent.parse_and_optimize(user_query)
    print(f"[Agent 规划结果]:\n{plan}")

    # 5. 执行子事件检索（带有 Agent 自我反思重试闭环）
    event_results = {}
    for event in plan["sub_events"]:
        eid = event["event_id"]
        desc_zh = event["description_zh"]
        queries_en = event["visual_queries_en"]

        print(f"\n[检索子事件 {eid}]: '{desc_zh}' -> 初始视觉词: {queries_en}")
        matches = retriever.search_single_event(queries_en)

        # 【智能体闭环核心】：如果第一次没搜到，触发 Agent 反思并改写查询词重试！
        if not matches:
            print(f"  [!] 子事件 {eid} 初次检索为空，触发 Agent 自我反思改写...")
            new_queries_en = agent.reflect_and_rewrite(desc_zh, queries_en)
            print(f"  [Agent 反思新词]: {new_queries_en}")
            matches = retriever.search_single_event(new_queries_en, threshold=0.18)

        print(f"  -> 找到 {len(matches)} 个候选时间片段")
        event_results[eid] = matches

    # 6. 复杂时序约束验证与最终排序
    print("\n[时序推理引擎] 正在验证事件先后约束...")
    final_results = retriever.verify_temporal_constraints(event_results, plan.get("temporal_constraints", []))

    # 7. 输出最终检索结果
    print("\n==================== 最终检索结果 ====================")
    if not final_results:
        print("未找到完全符合所有复杂约束的视频片段。")
    else:
        for i, res in enumerate(final_results, 1):
            print(
                f"Top {i} | 视频: {res['video_id']} | 时间段: {res['start_time']}s - {res['end_time']}s | 综合得分: {res['score']}")
            print(f"      匹配轨迹: {res['detail']}")


if __name__ == "__main__":
    main()