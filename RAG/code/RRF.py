def rrf_fuse(rankings, k=60):
    """把多路检索结果按 RRF 融合成一路。

    rankings：二维序列，每个元素是一路检索结果，
              内部按名次从前往后排列（第 1 个就是第 1 名）。
    k：平滑常数，必须大于 0。

    返回 (fused, details)：
      fused   融合后的 [(文档 id, 分数), ...]，按分数从高到低排序；
              分数相同时，先出现的文档排在前面。
      details 每个文档在各路中的名次和本路贡献，便于核对计算过程。
    """
    if k <= 0:
        raise ValueError("k 必须大于 0")
    if not rankings:
        raise ValueError("至少提供一路检索结果")

    scores = {}
    details = {}
    first_seen = {}  # 记录文档第一次出现的先后，用于同分时稳定排序

    for list_index, ranking in enumerate(rankings, 1):
        seen = set()
        for rank, document_id in enumerate(ranking, 1):
            if document_id in seen:
                raise ValueError(
                    f"第 {list_index} 路检索结果里重复出现：{document_id}"
                )
            seen.add(document_id)

            # RRF 的核心：只把名次换算成分数，和原始相似度无关。
            contribution = 1 / (k + rank) 
            scores[document_id] = scores.get(document_id, 0.0) + contribution
            details.setdefault(document_id, []).append(
                (list_index, rank, contribution)
            )
            first_seen.setdefault(document_id, len(first_seen))
# 排序
    fused = sorted(
        scores.items(),
        key=lambda item: (-item[1], first_seen[item[0]]),
    )
    return fused, details

# 把计算过程打印出来
def show_fusion(rankings, labels, k=60):
    """运行 RRF 并打印各路结果、逐文档计算过程和最终排名。"""
    if len(labels) != len(rankings):
        raise ValueError("labels 数量必须与 rankings 一致")

    fused, details = rrf_fuse(rankings, k=k)

    print(f"RRF 公式：score(d) = Σ 1 / ({k} + rank)")
    for label, ranking in zip(labels, rankings):
        print(f"\n{label}：")
        for rank, document_id in enumerate(ranking, 1):
            print(f"  第 {rank} 名：{document_id}")

    print("\n逐文档计算：")
    for document_id, score in fused:
        print(f"\n{document_id}")
        for list_index, rank, contribution in details[document_id]:
            print(f"  {labels[list_index - 1]} 第 {rank} 名："
                  f"1/({k}+{rank}) = {contribution:.6f}")
        print(f"  合计：{score:.6f}")

    print("\n最终融合排名：")
    for position, (document_id, score) in enumerate(fused, 1):
        print(f"  {position}. {document_id}  {score:.6f}")


def main():
    # 两路检索结果：同一批候选，排列顺序不同。
    rankings = [
        ["Runnable 定义", "LCEL 流程", "PromptTemplate 对比"],
        ["Runnable 定义", "常见错误", "LCEL 流程"],
    ]
    labels = ["稠密检索（语义）", "稀疏检索（关键词）"]
    show_fusion(rankings, labels)


if __name__ == "__main__":
    main()
