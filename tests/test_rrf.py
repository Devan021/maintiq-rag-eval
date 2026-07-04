from maintiq.retrieval import RetrievalHit, reciprocal_rank_fusion


def make_hit(chunk_id: str, document_id: str) -> RetrievalHit:
    return RetrievalHit(
        id=chunk_id,
        document_id=document_id,
        asset_id="PUMP-101",
        doc_type="sop",
        section_path="Test",
        content="Test content",
        metadata={},
    )


def test_rrf_rewards_results_seen_by_both_retrievers() -> None:
    fused = reciprocal_rank_fusion(
        {
            "dense": [make_hit("a", "doc_a"), make_hit("b", "doc_b")],
            "sparse": [make_hit("b", "doc_b"), make_hit("c", "doc_c")],
        },
        rrf_k=60,
    )

    assert [hit.id for hit in fused] == ["b", "a", "c"]
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
