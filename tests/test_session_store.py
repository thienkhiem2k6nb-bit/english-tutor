import multiprocessing
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from tutor.session_store import SessionStore


def _worker(path, name, n):
    store = SessionStore(path)
    for i in range(n):
        store.add("shared", "paper", f"{name}-{i}", "ok", 0.2)


def test_processes_starting_and_writing_together(tmp_path):
    path = str(tmp_path / "s.db")
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(path, f"w{k}", 20)) for k in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0] * 4
    users = [t.user for t in SessionStore(path).turns("shared", "paper")]
    assert len(users) == len(set(users)) == 80
    for k in range(4):                                   # each writer's order is preserved
        assert [u for u in users if u.startswith(f"w{k}-")] == [f"w{k}-{i}" for i in range(20)]


def test_threads_share_one_store(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: (store.add(f"s{i % 4}", "paper", str(i), "ok", 0.2),
                                 store.turns("s0", "paper")), range(80)))
    assert sum(len(store.turns(f"s{k}", "paper")) for k in range(4)) == 80


def test_sessions_and_modes_are_separate_and_trimmed(tmp_path):
    store = SessionStore(tmp_path / "s.db", max_turns=3)
    for i in range(5):
        store.add("a", "paper", str(i), "ok", 0.2)
    store.add("a", "bilingual", "en", "ok", 0.2)
    store.add("b", "paper", "x", "ok", 0.2)
    assert [t.user for t in store.turns("a", "paper")] == ["2", "3", "4"]
    assert [t.user for t in store.turns("a", "bilingual")] == ["en"]
    store.delete("a")
    assert store.turns("a", "paper") == store.turns("a", "bilingual") == []
    assert len(store.turns("b", "paper")) == 1


def test_old_sessions_are_removed_at_startup(tmp_path):
    store = SessionStore(tmp_path / "s.db")
    store.add("old", "paper", "x", "ok", 0.2)
    store.add("new", "paper", "x", "ok", 0.2)
    conn = sqlite3.connect(store.path)
    conn.execute("UPDATE turns SET created_at = ? WHERE session_id = 'old'",
                 (time.time() - 31 * 86400,))
    conn.commit()
    conn.close()
    store = SessionStore(tmp_path / "s.db")
    assert store.turns("old", "paper") == [] and len(store.turns("new", "paper")) == 1


def test_memory_database_is_refused():
    with pytest.raises(ValueError):
        SessionStore(":memory:")
