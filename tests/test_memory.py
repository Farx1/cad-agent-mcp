from agent.memory import Memory


def fake_embed(text):
    return [text.count("plate") + 0.01, text.count("flange") + 0.01, text.count("bracket") + 0.01]


def test_retrieval_ranks_by_similarity_and_excludes_own_task(tmp_path):
    m = Memory(tmp_path / "bank.jsonl", embed=fake_embed)
    m.add("t-plate", "plate with holes", [{"name": "box", "args": {"length": 100}}])
    m.add("t-flange", "flange flange", [{"name": "cylinder", "args": {"diameter": 100}}])
    m.add("t-bracket", "bracket", [{"name": "box", "args": {"length": 60}}])

    assert [h["task_id"] for h in m.search("a flange", k=1)] == ["t-flange"]
    assert "t-flange" not in [h["task_id"] for h in m.search("a flange", k=3, exclude=frozenset({"t-flange"}))]
    m.add("t-flange", "flange flange", [{"name": "cylinder", "args": {"diameter": 100}}])
    hits = [h["task_id"] for h in m.search("flange", k=2)]
    assert hits[0] == "t-flange" and len(set(hits)) == 2
    assert len(Memory(tmp_path / "bank.jsonl", embed=fake_embed).entries) == 4
    prompt = Memory.as_prompt(m.search("plate", k=1))
    assert "plate with holes" in prompt and 'box({"length": 100})' in prompt


def test_search_skips_entries_of_other_dimension(tmp_path):
    m = Memory(tmp_path / "bank.jsonl", embed=fake_embed)
    m.add("t-old", "plate", [])
    assert Memory(tmp_path / "bank.jsonl", embed=lambda t: [1, 2]).search("plate") == []
    m2 = Memory(tmp_path / "bank.jsonl", embed=lambda t: [1, 2])
    m2.add("t-new", "plate", [])
    assert [h["task_id"] for h in m2.search("plate", k=2)] == ["t-new"]


def test_load_drops_entries_without_required_keys(tmp_path):
    path = tmp_path / "bank.jsonl"
    path.write_text(
        '{"request": "x"}\n{"task_id": "a"}\n{"embedding": [1]}\n[1]\n{"task_id": "ok", "embedding": [1, 2]}\n',
        encoding="utf-8",
    )
    m = Memory(path, embed=lambda t: [1, 2])
    assert [e["task_id"] for e in m.entries] == ["ok"]
    assert [h["task_id"] for h in m.search("x")] == ["ok"]
