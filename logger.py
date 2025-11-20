# logger.py - global async log stream for SSE
import asyncio
import json
from typing import Callable, List

class LogStreamer:
    def __init__(self):
        self.subscribers: List[asyncio.Queue] = []

    async def stream(self):
        """Creates and returns a new async queue for a client."""
        q = asyncio.Queue()
        self.subscribers.append(q)
        try:
            while True:
                msg = await q.get()
                yield f"data: {json.dumps(msg)}\n\n"
        finally:
            self.subscribers.remove(q)

    def push(self, message: str):
        """Broadcast log message to all listeners."""
        payload = {"event": "log", "message": message}
        for q in self.subscribers:
            q.put_nowait(payload)

# global shared logger instance
log_stream = LogStreamer()

def log(msg: str):
    """Simple helper to push a log event."""
    print(msg)  # still print to console
    log_stream.push(msg)
