"""Kafka-backed flywheel events with transactional outbox and idempotent inbox."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import json
import logging
from threading import Event, Lock, Thread
from time import sleep
from typing import Any

from config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_CLIENT_ID,
    KAFKA_CONSUMER_GROUP,
    KAFKA_ENABLED,
    KAFKA_FLYWHEEL_TOPIC,
    KAFKA_PUBLISH_INTERVAL_SECONDS,
)
from lab.store import now, store, uid


logger = logging.getLogger(__name__)
EventHandler = Callable[[dict[str, Any]], dict[str, Any]]


def build_event(
    event_type: str,
    *,
    aggregate_type: str,
    aggregate_id: str,
    data: dict[str, Any],
    event_id: str | None = None,
) -> dict[str, Any]:
    return {
        "event_id": event_id or uid("evt"),
        "event_type": event_type,
        "schema_version": 1,
        "occurred_at": now(),
        "producer": KAFKA_CLIENT_ID,
        "aggregate": {"type": aggregate_type, "id": aggregate_id},
        "data": data,
    }


def enqueue_event(db, event: dict[str, Any], *, topic: str = KAFKA_FLYWHEEL_TOPIC) -> str:
    """Write an event into an existing business transaction."""
    ts = now()
    db.execute(
        """INSERT INTO event_outbox(
        id,event_type,aggregate_type,aggregate_id,topic,event_key,payload_json,status,
        attempts,next_attempt_at,created_at,updated_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            event["event_id"],
            event["event_type"],
            event["aggregate"]["type"],
            event["aggregate"]["id"],
            topic,
            event["aggregate"]["id"],
            json.dumps(event, ensure_ascii=False),
            "pending",
            0,
            ts,
            ts,
            ts,
        ),
    )
    return event["event_id"]


class KafkaFlywheelRuntime:
    def __init__(self) -> None:
        self._stop = Event()
        self._lock = Lock()
        self._topic_lock = Lock()
        self._topic_ready = False
        self._threads: list[Thread] = []
        self._handler: EventHandler | None = None
        self._producer = None
        self._consumer = None
        self._state = "disabled" if not KAFKA_ENABLED else "stopped"
        self._last_error = ""
        self._last_published_at: str | None = None
        self._last_consumed_at: str | None = None

    def start(self, handler: EventHandler) -> None:
        if not KAFKA_ENABLED:
            return
        with self._lock:
            if self._threads:
                return
            self._handler = handler
            self._stop.clear()
            self._state = "starting"
            self._threads = [
                Thread(target=self._publisher_loop, name="kafka-outbox-publisher", daemon=True),
                Thread(target=self._consumer_loop, name="kafka-flywheel-consumer", daemon=True),
            ]
            for thread in self._threads:
                thread.start()

    def stop(self) -> None:
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=5)
        self._threads = []
        if self._producer is not None:
            self._producer.flush(3)
        if self._consumer is not None:
            self._consumer.close()
        self._producer = None
        self._consumer = None
        self._state = "stopped" if KAFKA_ENABLED else "disabled"

    @staticmethod
    def _new_producer():
        from confluent_kafka import Producer

        return Producer({
            "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
            "client.id": KAFKA_CLIENT_ID,
            "enable.idempotence": True,
            "acks": "all",
            "message.send.max.retries": 5,
        })

    @staticmethod
    def _new_consumer():
        from confluent_kafka import Consumer

        consumer = Consumer({
            "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
            "client.id": f"{KAFKA_CLIENT_ID}-consumer",
            "group.id": KAFKA_CONSUMER_GROUP,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        })
        consumer.subscribe([KAFKA_FLYWHEEL_TOPIC])
        return consumer

    def _ensure_topic(self) -> None:
        if self._topic_ready:
            return
        with self._topic_lock:
            if self._topic_ready:
                return
            from confluent_kafka.admin import AdminClient, NewTopic

            admin = AdminClient({
                "bootstrap.servers": KAFKA_BOOTSTRAP_SERVERS,
                "client.id": f"{KAFKA_CLIENT_ID}-admin",
            })
            future = admin.create_topics([
                NewTopic(KAFKA_FLYWHEEL_TOPIC, num_partitions=1, replication_factor=1),
            ])[KAFKA_FLYWHEEL_TOPIC]
            try:
                future.result(10)
            except Exception as exc:
                if "TOPIC_ALREADY_EXISTS" not in str(exc) and "Topic already exists" not in str(exc):
                    raise
            self._topic_ready = True

    def _set_error(self, exc: Exception) -> None:
        self._state = "degraded"
        self._last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        logger.warning("Kafka flywheel runtime degraded: %s", self._last_error)

    def _publisher_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._ensure_topic()
                if self._producer is None:
                    self._producer = self._new_producer()
                rows = store.query(
                    """SELECT * FROM event_outbox
                    WHERE status IN ('pending','failed') AND (next_attempt_at IS NULL OR next_attempt_at<=?)
                    ORDER BY created_at LIMIT 20""",
                    (now(),),
                )
                for row in rows:
                    self._producer.produce(
                        row["topic"],
                        key=row["event_key"].encode("utf-8"),
                        value=row["payload_json"].encode("utf-8"),
                        headers={"event_id": row["id"], "event_type": row["event_type"]},
                    )
                    remaining = self._producer.flush(5)
                    if remaining:
                        raise RuntimeError(f"Kafka delivery timeout: {remaining} message(s) pending")
                    ts = now()
                    store.execute(
                        """UPDATE event_outbox SET status='published',attempts=attempts+1,
                        published_at=?,last_error=NULL,updated_at=? WHERE id=?""",
                        (ts, ts, row["id"]),
                    )
                    self._last_published_at = ts
                self._state = "running"
                self._last_error = ""
            except Exception as exc:
                self._set_error(exc)
                retry_at = (datetime.now(timezone.utc) + timedelta(seconds=5)).isoformat()
                store.execute(
                    """UPDATE event_outbox SET status='failed',attempts=attempts+1,
                    next_attempt_at=?,last_error=?,updated_at=?
                    WHERE status IN ('pending','failed')""",
                    (retry_at, self._last_error, now()),
                )
            self._stop.wait(max(0.2, KAFKA_PUBLISH_INTERVAL_SECONDS))

    def _consumer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._ensure_topic()
                if self._consumer is None:
                    self._consumer = self._new_consumer()
                event_id = ""
                message = self._consumer.poll(1)
                if message is None:
                    continue
                if message.error():
                    raise RuntimeError(str(message.error()))
                event = json.loads(message.value().decode("utf-8"))
                event_id = str(event.get("event_id") or "")
                if not event_id or int(event.get("schema_version", 0)) != 1:
                    raise ValueError("Invalid flywheel event envelope")
                existing = store.one("SELECT status FROM event_inbox WHERE event_id=?", (event_id,))
                if existing and existing["status"] == "consumed":
                    self._consumer.commit(message=message, asynchronous=False)
                    continue
                ts = now()
                store.execute(
                    """INSERT INTO event_inbox(
                    event_id,event_type,topic,partition_id,offset_id,status,attempts,payload_json,
                    received_at,updated_at
                    ) VALUES(?,?,?,?,?,'processing',1,?,?,?)
                    ON CONFLICT(event_id) DO UPDATE SET status='processing',attempts=event_inbox.attempts+1,
                    last_error=NULL,updated_at=excluded.updated_at""",
                    (
                        event_id,
                        event["event_type"],
                        message.topic(),
                        message.partition(),
                        message.offset(),
                        json.dumps(event, ensure_ascii=False),
                        ts,
                        ts,
                    ),
                )
                result = self._handler(event) if self._handler is not None else {"status": "ignored"}
                consumed_at = now()
                store.execute(
                    """UPDATE event_inbox SET status='consumed',result_json=?,consumed_at=?,
                    last_error=NULL,updated_at=? WHERE event_id=?""",
                    (json.dumps(result, ensure_ascii=False), consumed_at, consumed_at, event_id),
                )
                self._consumer.commit(message=message, asynchronous=False)
                self._last_consumed_at = consumed_at
                self._state = "running"
                self._last_error = ""
            except Exception as exc:
                self._set_error(exc)
                try:
                    if "event_id" in locals() and event_id:
                        store.execute(
                            "UPDATE event_inbox SET status='failed',last_error=?,updated_at=? WHERE event_id=?",
                            (self._last_error, now(), event_id),
                        )
                except Exception:
                    pass
                sleep(1)

    def status(self) -> dict[str, Any]:
        counts = {
            "outbox_pending": store.one(
                "SELECT COUNT(*) n FROM event_outbox WHERE status IN ('pending','failed')"
            )["n"],
            "outbox_published": store.one(
                "SELECT COUNT(*) n FROM event_outbox WHERE status='published'"
            )["n"],
            "inbox_consumed": store.one(
                "SELECT COUNT(*) n FROM event_inbox WHERE status='consumed'"
            )["n"],
            "inbox_failed": store.one(
                "SELECT COUNT(*) n FROM event_inbox WHERE status='failed'"
            )["n"],
        }
        recent = store.query(
            """SELECT event_id,event_type,topic,status,attempts,result_json,last_error,
            received_at,consumed_at FROM event_inbox ORDER BY received_at DESC LIMIT 20"""
        )
        for item in recent:
            item["result"] = json.loads(item.pop("result_json") or "{}")
        return {
            "enabled": KAFKA_ENABLED,
            "state": self._state,
            "bootstrap_servers": KAFKA_BOOTSTRAP_SERVERS,
            "topic": KAFKA_FLYWHEEL_TOPIC,
            "consumer_group": KAFKA_CONSUMER_GROUP,
            "last_error": self._last_error,
            "last_published_at": self._last_published_at,
            "last_consumed_at": self._last_consumed_at,
            "counts": counts,
            "recent_events": recent,
        }


kafka_flywheel = KafkaFlywheelRuntime()
