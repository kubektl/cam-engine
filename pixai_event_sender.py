import requests
from typing import List, Dict, Any
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import json
import time

class PixaiEventSender:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.events_endpoint = f"{self.base_url}/events"
        self.errors_endpoint = f"{self.base_url}/errors"
        # Configure retries
        self.session = requests.Session()
        retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        self.session.mount('http://', HTTPAdapter(max_retries=retries))
        self.session.mount('https://', HTTPAdapter(max_retries=retries))

    def send_events(self, events: List[Dict[str, Any]]):
        for event in events:
            # Determine endpoint based on event_type
            endpoint = self.errors_endpoint if event.get("event_type") == "error_event" else self.events_endpoint
            payload = {
                "camera_id": event.get("camera_id", "1"),
                "ai_engine_id": event.get("ai_engine_id", "1"),
                "event_type": event.get("event_type"),
                "confidence": event.get("confidence"),
                "details": event.get("details"),
                "error_code": event.get("error_code", "unknown"),  # New field for error tracking
                "timestamp": event.get("timestamp", time.time())
            }
            try:
                response = self.session.post(endpoint, json=payload, timeout=10)
                response.raise_for_status()
                print(f"Sent event to {endpoint}: {payload} | Response: {response.status_code}")
            except Exception as e:
                print(f"Failed to send event to {endpoint}: {payload} | Error: {e}")

    @staticmethod
    def parse_events(response_content: str) -> List[Dict[str, Any]]:
        try:
            events = json.loads(response_content)
            if isinstance(events, list):
                for event in events:
                    event.pop("timestamp", None)  # Remove timestamp if present
                return events
            else:
                print("Response content is not a list.")
                return []
        except Exception as e:
            print(f"Error parsing events: {e}")
            return []