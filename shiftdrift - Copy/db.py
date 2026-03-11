"""
MongoDB database layer for Sensor Drift Detection.
Set MONGODB_URI (default: mongodb://localhost:27017/) to use MongoDB.
"""
import os

_MONGO_CLIENT = None
_DB = None

DB_NAME = "sensor_drift"
USERS_COLLECTION = "users"
DRIFT_LOGS_COLLECTION = "drift_logs"


def _get_uri() -> str:
    return os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")


def get_client():
    """Return MongoDB client (lazy init). Raises if connection fails."""
    global _MONGO_CLIENT
    if _MONGO_CLIENT is None:
        from pymongo import MongoClient
        uri = _get_uri()
        _MONGO_CLIENT = MongoClient(uri, serverSelectionTimeoutMS=5000)
        _MONGO_CLIENT.admin.command("ping")
    return _MONGO_CLIENT


def get_db():
    """Return database instance."""
    global _DB
    if _DB is None:
        _DB = get_client()[DB_NAME]
    return _DB


def users_collection():
    """Return users collection."""
    return get_db()[USERS_COLLECTION]


def drift_logs_collection():
    """Return drift_logs collection (for storing analysis results)."""
    return get_db()[DRIFT_LOGS_COLLECTION]


def ensure_indexes():
    """Create unique indexes on users (username, email). Idempotent."""
    col = users_collection()
    col.create_index("username", unique=True)
    col.create_index("email", unique=True)


def is_connected() -> bool:
    """Return True if MongoDB is reachable."""
    try:
        get_client().admin.command("ping")
        return True
    except Exception:
        return False
