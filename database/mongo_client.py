"""
database/mongo_client.py
─────────────────────────
Async MongoDB Atlas client using Motor.

Collections:
  violations — red-light violation events
  vehicles   — vehicle passage logs (optional analytics)

Usage:
    db = MongoDBClient()
    await db.connect()
    await db.log_violation(violation_event)
    await db.close()

For sync contexts, use the sync helper log_violation_sync().
"""
from __future__ import annotations

import time
from typing import Any

import config
from violation.violation_detector import ViolationEvent
from utils.logger import logger


class MongoDBClient:
    """
    Wraps Motor (async) MongoDB client.
    Falls back gracefully if MONGO_URI is not configured.
    """

    def __init__(self) -> None:
        self._client = None
        self._db     = None
        self._enabled = bool(config.MONGO_URI)

    async def connect(self) -> None:
        if not self._enabled:
            logger.warning("MongoDB URI not set — violation logging disabled.")
            return
        try:
            from motor.motor_asyncio import AsyncIOMotorClient
            self._client = AsyncIOMotorClient(config.MONGO_URI)
            self._db     = self._client[config.MONGO_DB]
            # Ping to verify connection
            await self._client.admin.command("ping")
            logger.info(f"✅ MongoDB connected → {config.MONGO_DB}")
        except Exception as exc:
            logger.error(f"MongoDB connection failed: {exc}")
            self._client = None
            self._db     = None

    async def close(self) -> None:
        if self._client:
            self._client.close()

    async def log_violation(self, event: ViolationEvent) -> str | None:
        """Insert a violation event and return the inserted _id as string."""
        if self._db is None:
            return None
        doc = {
            "vehicle_id":     event.vehicle_id,
            "number_plate":   event.number_plate,
            "timestamp":      event.timestamp,
            "lane_id":        event.lane_id,
            "violation_type": event.violation_type,
            "image_path":     event.image_path,
            "image_b64":      event.image_b64,
            "confidence":     event.confidence,
            "created_at":     time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            result = await self._db[config.MONGO_COL_VIOLATIONS].insert_one(doc)
            logger.info(f"Violation logged: {result.inserted_id}")
            return str(result.inserted_id)
        except Exception as exc:
            logger.error(f"Failed to log violation: {exc}")
            return None

    async def log_vehicle(self, lane_id: int, track_id: int, plate: str,
                          class_name: str, direction: str = "down") -> None:
        """Optional: log every vehicle passage for analytics."""
        if self._db is None:
            return
        doc = {
            "lane_id":    lane_id,
            "track_id":   track_id,
            "plate":      plate,
            "class_name": class_name,
            "direction":  direction,
            "timestamp":  time.time(),
        }
        try:
            await self._db[config.MONGO_COL_VEHICLES].insert_one(doc)
        except Exception as exc:
            logger.debug(f"Vehicle log error: {exc}")

    async def get_recent_violations(self, limit: int = 20) -> list[dict]:
        if self._db is None:
            return []
        try:
            cursor = (
                self._db[config.MONGO_COL_VIOLATIONS]
                .find({}, {"_id": 0, "image_b64": 0})
                .sort("timestamp", -1)
                .limit(limit)
            )
            return await cursor.to_list(length=limit)
        except Exception:
            return []

    async def get_stats(self) -> dict[str, Any]:
        if self._db is None:
            return {}
        try:
            total = await self._db[config.MONGO_COL_VIOLATIONS].count_documents({})
            return {"total_violations": total}
        except Exception:
            return {}
