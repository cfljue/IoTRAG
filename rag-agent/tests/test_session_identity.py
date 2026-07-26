from pathlib import Path
import sys
import types


# Keep this unit test independent from the application's dotenv-based config.
fake_config = types.ModuleType("config")
fake_config.REDIS_ENABLED = True
fake_config.REDIS_REQUIRED = False
fake_config.REDIS_SESSION_TTL = 0
fake_config.REDIS_URL = "redis://localhost:6379/0"
fake_config.REDIS_KEY_PREFIX = "test:iotrag"
original_config = sys.modules.get("config")
sys.modules["config"] = fake_config
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import session_store

if original_config is None:
    sys.modules.pop("config", None)
else:
    sys.modules["config"] = original_config


class FakeRedis:
    def __init__(self):
        self.values = {}
        self.zsets = {}

    def pipeline(self):
        return self

    def execute(self):
        return []

    def set(self, key, value, **_kwargs):
        self.values[key] = value

    def get(self, key):
        return self.values.get(key)

    def delete(self, *keys):
        for key in keys:
            self.values.pop(key, None)
            self.zsets.pop(key, None)

    def zadd(self, key, values):
        self.zsets.setdefault(key, {}).update(values)

    def zrem(self, key, member):
        self.zsets.setdefault(key, {}).pop(member, None)

    def zrange(self, key, _start, _end):
        return list(self.zsets.get(key, {}))

    def zrevrange(self, key, _start, _end, withscores=False):
        items = sorted(self.zsets.get(key, {}).items(), key=lambda item: item[1], reverse=True)
        return items if withscores else [item[0] for item in items]

    def exists(self, key):
        return key in self.values or key in self.zsets

    def rename(self, old, new):
        if old in self.values:
            self.values[new] = self.values.pop(old)
        elif old in self.zsets:
            self.zsets[new] = self.zsets.pop(old)

    def ttl(self, _key):
        return -1


def test_title_metadata_is_separate_from_immutable_session_id(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "_client", fake)
    original_title = "\u521b\u5efa\u4ea7\u54c1"
    updated_title = "\u65b0\u7684\u6807\u9898"
    messages = [{"role": "user", "content": original_title}]

    assert session_store.save_messages("session_immutable", messages) is True
    assert session_store.save_session_meta("session_immutable", original_title) is True
    assert session_store.load_messages("session_immutable") == messages
    assert session_store.load_session_meta("session_immutable")["title"] == original_title

    session_store.save_session_meta("session_immutable", updated_title)

    assert session_store.load_messages("session_immutable") == messages
    assert session_store.load_session_meta("session_immutable")["title"] == updated_title


def test_legacy_key_migration_moves_data_but_preserves_title(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(session_store, "_client", fake)
    legacy_title = "\u65e7\u6807\u9898"
    new_session_id = "session_0123456789abcdef0123456789abcdef"
    session_store.save_messages(legacy_title, [{"role": "user", "content": "\u95ee\u9898"}])
    session_store.save_session_meta(legacy_title, legacy_title)

    session_store.rename_messages(legacy_title, new_session_id)

    assert session_store.load_messages(legacy_title) is None
    assert session_store.load_messages(new_session_id)
    assert session_store.load_session_meta(new_session_id)["title"] == legacy_title
