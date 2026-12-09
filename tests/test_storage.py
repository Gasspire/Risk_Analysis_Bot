from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
import pytest

from models import BotStateEnum, SessionStateData
from storage.chat_repository import ChatRepository
from storage.file_utils import (
    atomic_write_json,
    atomic_write_text,
    decode_text_bytes,
    ensure_safe_path,
    get_path_lock,
    read_text_with_fallback,
    sanitize_safe_name,
    strict_sanitize_name,
)
from storage.session_repository import SessionRepository


def test_session_repository_save_load_and_missing(tmp_path, sample_threat_factory):
    filepath = tmp_path / "session.json"
    repo = SessionRepository(filepath=str(filepath))

    default_state = repo.load(default_context="Custom Test Scenario")
    assert default_state.general_context == "Custom Test Scenario"
    assert default_state.bot_state == BotStateEnum.IDLE

    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        general_context="Scenario B",
        assessment_results=[
            sample_threat_factory(
                threat_id="1",
                threat="Threat One",
                affected_assets="Asset One",
                security_measures="Control One",
                likelihood=3,
                impact=5,
                risk_factor=15,
            )
        ],
    )
    repo.save(state)
    loaded = repo.load()
    assert loaded.bot_state == BotStateEnum.DISCUSSING_THREAT
    assert loaded.general_context == "Scenario B"
    assert len(loaded.assessment_results) == 1
    assert loaded.assessment_results[0].risk_factor == 15


def test_session_repository_corrupted_json(tmp_path):
    filepath = tmp_path / "bad_session.json"
    filepath.write_text("{not valid json", encoding="utf-8")
    repo = SessionRepository(filepath=str(filepath))

    loaded = repo.load(default_context="Fallback Scenario")
    assert loaded.general_context == "Fallback Scenario"
    assert loaded.assessment_results == []

    corrupt_backup = tmp_path / "bad_session.json.corrupt"
    assert corrupt_backup.exists()
    assert corrupt_backup.read_text(encoding="utf-8") == "{not valid json"
    assert not filepath.exists()


def test_chat_repository_crud_and_sorting(tmp_path):
    chats_dir = tmp_path / "chats"
    repo = ChatRepository(chats_dir=str(chats_dir))

    assert repo.list_chats() == []
    assert repo.load_chat("nonexistent") == []
    assert repo.delete_chat("nonexistent") is False

    c1 = repo.create_chat("Scenario: Alpha?")
    assert c1 == "Scenario Alpha"
    c2 = repo.create_chat("Scenario Alpha")
    assert c2 == "Scenario Alpha_1"
    c3 = repo.create_chat()
    assert c3.startswith("Chat_")

    repo.save_chat(c1, [{"role": "user", "content": "hi"}])
    time.sleep(0.02)
    repo.save_chat(c2, [{"role": "assistant", "content": "hello"}])

    listed = repo.list_chats()
    assert listed[0] == c2
    assert c1 in listed
    assert repo.load_chat(c1) == [{"role": "user", "content": "hi"}]

    dict_path = os.path.join(str(chats_dir), "dict_chat.json")
    with open(dict_path, "w", encoding="utf-8") as f:
        json.dump({"messages": [{"role": "user", "content": "from dict"}]}, f)
    assert repo.load_chat("dict_chat") == [{"role": "user", "content": "from dict"}]

    bad_path = os.path.join(str(chats_dir), "broken.json")
    with open(bad_path, "w", encoding="utf-8") as f:
        f.write("{broken")
    assert repo.load_chat("broken") == []

    for invalid_name in ("///", "..", ".", "   "):
        ok, msg = repo.rename_chat(c3, invalid_name)
        assert ok is False
        assert "is invalid" in msg

    ok, msg = repo.rename_chat("missing_chat", "NewName")
    assert ok is False

    ok, msg = repo.rename_chat(c1, c1)
    assert ok is True
    assert msg == c1

    ok, msg = repo.rename_chat(c1, c2)
    assert ok is False

    ok, msg = repo.rename_chat(c1, "Renamed_Chat")
    assert ok is True
    assert msg == "Renamed_Chat"
    assert repo.load_chat("Renamed_Chat") == [{"role": "user", "content": "hi"}]

    assert repo.delete_chat("Renamed_Chat") is True
    assert "Renamed_Chat" not in repo.list_chats()


def test_session_repository_multithreaded_concurrency(tmp_path):
    filepath = tmp_path / "concurrent_session.json"
    repo = SessionRepository(filepath=str(filepath))

    def worker(worker_id: int) -> None:
        for iteration in range(25):
            state = SessionStateData(
                bot_state=BotStateEnum.DISCUSSING_THREAT,
                general_context=f"worker-{worker_id}-iter-{iteration}",
            )
            repo.save(state)
            loaded = repo.load(default_context="fallback")
            assert loaded.general_context.startswith("worker-")

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, idx) for idx in range(8)]
        for future in futures:
            future.result()

    assert filepath.exists()
    raw_data = json.loads(filepath.read_text(encoding="utf-8"))
    validated = SessionStateData.model_validate(raw_data)
    assert validated.general_context.startswith("worker-")

    leftover_tmp = [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")]
    assert leftover_tmp == []


def test_chat_repository_multithreaded_concurrency(tmp_path):
    chats_dir = tmp_path / "chats"
    repo = ChatRepository(chats_dir=str(chats_dir))
    chat_name = repo.create_chat("Shared_Chat")

    def worker(worker_id: int) -> None:
        for iteration in range(25):
            messages = [
                {"role": "user", "content": f"w{worker_id}-i{iteration}"},
                {"role": "assistant", "content": f"ack-{worker_id}-{iteration}"},
            ]
            repo.save_chat(chat_name, messages)
            loaded = repo.load_chat(chat_name)
            assert isinstance(loaded, list)
            assert len(loaded) == 2

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(worker, idx) for idx in range(8)]
        for future in futures:
            future.result()

    final_path = chats_dir / f"{chat_name}.json"
    assert final_path.exists()
    final_data = json.loads(final_path.read_text(encoding="utf-8"))
    assert isinstance(final_data, list)
    assert len(final_data) == 2

    leftover_tmp = [f for f in os.listdir(chats_dir) if f.startswith(".tmp_")]
    assert leftover_tmp == []


def test_multi_workspace_isolation(tmp_path):
    alice_dir = tmp_path / "workspaces" / "alice"
    bob_dir = tmp_path / "workspaces" / "bob"

    alice_session = SessionRepository(filepath=str(alice_dir / "session.json"))
    bob_session = SessionRepository(filepath=str(bob_dir / "session.json"))

    assert alice_session.filepath != bob_session.filepath
    alice_session.save(SessionStateData(general_context="Alice Context"))
    bob_session.save(SessionStateData(general_context="Bob Context"))

    assert alice_session.load().general_context == "Alice Context"
    assert bob_session.load().general_context == "Bob Context"

    alice_chats = ChatRepository(chats_dir=str(alice_dir / "chats"))
    bob_chats = ChatRepository(chats_dir=str(bob_dir / "chats"))

    alice_chats.save_chat("analysis", [{"role": "user", "content": "Alice msg"}])
    bob_chats.save_chat("report", [{"role": "user", "content": "Bob msg"}])

    assert alice_chats.list_chats() == ["analysis"]
    assert bob_chats.list_chats() == ["report"]
    assert alice_chats.load_chat("report") == []
    assert bob_chats.load_chat("analysis") == []
    assert alice_chats.load_chat("analysis") == [
        {"role": "user", "content": "Alice msg"}
    ]
    assert bob_chats.load_chat("report") == [{"role": "user", "content": "Bob msg"}]


def test_chat_repository_path_traversal_and_edge_case_names(tmp_path):
    chats_dir = tmp_path / "chats"
    repo = ChatRepository(chats_dir=str(chats_dir))
    real_chats_dir = os.path.realpath(str(chats_dir))

    malicious_names = [
        "..",
        ".",
        "...",
        "../../etc/passwd",
        ".hidden_file",
        "a" * 250,
    ]

    for raw_name in malicious_names:
        created_name = repo.create_chat(raw_name)
        repo.save_chat(created_name, [{"role": "user", "content": raw_name}])
        resolved_path = os.path.realpath(repo._get_path(created_name))

        assert os.path.commonpath([real_chats_dir, resolved_path]) == real_chats_dir
        assert resolved_path != real_chats_dir
        assert os.path.exists(resolved_path)
        assert not os.path.basename(resolved_path).startswith(".")
        assert len(created_name) <= 105


def test_ensure_safe_path_rejects_escape_and_base_dir(tmp_path):
    outside_candidate = os.path.join(str(tmp_path), "..", "outside.json")
    with pytest.raises(ValueError, match="Unsafe path outside base directory"):
        ensure_safe_path(str(tmp_path), outside_candidate)

    with pytest.raises(ValueError, match="Unsafe path outside base directory"):
        ensure_safe_path(str(tmp_path), str(tmp_path))

    inside_candidate = os.path.join(str(tmp_path), "nested", "ok.json")
    resolved = ensure_safe_path(str(tmp_path), inside_candidate)
    assert resolved == os.path.realpath(inside_candidate)


def test_atomic_write_json_cleans_up_temp_file_on_error(tmp_path):
    target = tmp_path / "failing.json"
    with pytest.raises(TypeError):
        atomic_write_json(str(target), {"bad": object()})

    assert not target.exists()
    leftover_tmp = [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")]
    assert leftover_tmp == []


def test_sanitize_safe_name_edge_cases():
    assert sanitize_safe_name("  ..hidden..name..  ") == "hiddenname"
    assert len(sanitize_safe_name("x" * 200, max_length=50)) == 50
    fallback = sanitize_safe_name("...", fallback_prefix="session")
    assert fallback.startswith("session_")


def test_strict_sanitize_name():
    assert strict_sanitize_name("  Valid Name?  ") == "Valid Name"
    assert strict_sanitize_name("x" * 150, max_length=40) == "x" * 40
    for empty_or_illegal in ("///", "..", ".", "   ", ""):
        assert strict_sanitize_name(empty_or_illegal) is None


def test_get_path_lock_normalizes_symlinks_via_realpath(tmp_path):
    target = tmp_path / "real_target.json"
    target.write_text("{}", encoding="utf-8")
    symlink = tmp_path / "alias_target.json"
    try:
        symlink.symlink_to(target)
    except OSError:
        pytest.skip("Symlink creation not supported in this environment")

    assert get_path_lock(str(symlink)) is get_path_lock(str(target))


def test_atomic_write_text_and_read_text_with_fallback(tmp_path):
    target = tmp_path / "notes.txt"
    atomic_write_text(str(target), "Contenuto €uro UTF-8")
    assert target.read_text(encoding="utf-8") == "Contenuto €uro UTF-8"

    cp1252_file = tmp_path / "cp1252.txt"
    cp1252_file.write_bytes("Regola €uro".encode("cp1252"))
    assert read_text_with_fallback(str(cp1252_file)) == "Regola €uro"

    corrupt_file = tmp_path / "corrupt.bin"
    corrupt_file.write_bytes(b"\x81\x8d\x8f\x90\x9d")
    assert read_text_with_fallback(str(corrupt_file), fallback_errors=None) is None
    assert (
        read_text_with_fallback(str(corrupt_file), fallback_errors="replace")
        is not None
    )
    assert read_text_with_fallback(str(tmp_path / "missing.txt")) is None
    assert decode_text_bytes(b"hello", fallback_errors=None) == "hello"
