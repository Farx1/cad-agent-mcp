from agent.memory import Memory


def fake_embed(text):  # bag of three keywords: enough to test ranking and exclusion without Ollama
    return [text.count("plate") + 0.01, text.count("flange") + 0.01, text.count("bracket") + 0.01]


def test_retrieval_ranks_by_similarity_and_excludes_own_task(tmp_path):
    m = Memory(tmp_path / "bank.jsonl", embed=fake_embed)
    m.add("t-plate", "plate with holes", [{"name": "box", "args": {"length": 100}}])
    m.add("t-flange", "flange flange", [{"name": "cylinder", "args": {"diameter": 100}}])
    m.add("t-bracket", "bracket", [{"name": "box", "args": {"length": 60}}])

    assert [h["task_id"] for h in m.search("a flange", k=1)] == ["t-flange"]
    assert "t-flange" not in [h["task_id"] for h in m.search("a flange", k=3, exclude=frozenset({"t-flange"}))]
    m.add("t-flange", "flange flange", [{"name": "cylinder", "args": {"diameter": 100}}])  # second seed
    hits = [h["task_id"] for h in m.search("flange", k=2)]
    assert hits[0] == "t-flange" and len(set(hits)) == 2  # never two copies of one task
    assert len(Memory(tmp_path / "bank.jsonl", embed=fake_embed).entries) == 4  # persisted
    prompt = Memory.as_prompt(m.search("plate", k=1))
    assert "plate with holes" in prompt and 'box({"length": 100})' in prompt
