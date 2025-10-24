import requests
from typing import List, Dict, Any

class PixaiEventSender:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip('/')
        self.endpoint = f"{self.base_url}/events"

    def send_events(self, events: List[Dict[str, Any]]):
        for event in events:
            payload = {
                "camera_id": event.get("camera_id",'1'),
                "ai_engine_id": event.get("ai_engine_id","1"),
                "event_type": event.get("event_type"),
                "confidence": event.get("confidence"),
                "details": event.get("details"),
            }
            try:
                response = requests.post(self.endpoint, json=payload)
                response.raise_for_status()
                print(f"Sent event: {payload} | Response: {response.status_code}")
            except Exception as e:
                print(f"Failed to send event: {payload} | Error: {e}")

    @staticmethod
    def parse_events(response_content: str) -> List[Dict[str, Any]]:
        import json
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