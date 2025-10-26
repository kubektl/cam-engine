from dotenv import load_dotenv
load_dotenv()
import cv2
import base64
import asyncio
import yaml
import numpy as np
import os
from openai import AsyncOpenAI
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from functools import partial
from fastapi.responses import FileResponse
from pixai_event_sender import PixaiEventSender
import time
import uvicorn

# Global flag to track background task status
background_task_running = False
background_task = None

# Configuration class
@dataclass
class Config:
    api_base_url: str
    api_key: str
    model: str
    temperature: float
    top_p: float
    video_path: Optional[str]
    image_paths: List[str]
    interval: float
    frames_per_interval: int
    include_past_messages: bool
    enable_until_here_happens: bool
    pixai_base_url: str
    camera: bool
    show_window: bool
    camera_config: Dict[str, Any]
    rtsp_url: Optional[str]
    process_fps: int
    max_frames_per_request: int
    master_server: Dict[str, str]

    @staticmethod
    def from_yaml(file_path: str) -> 'Config':
        try:
            with open(file_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if not config_data:
                raise ValueError("Empty or invalid YAML file")

            api_base_url = os.getenv('API_BASE_URL', config_data.get('api', {}).get('base_url', ''))
            if not api_base_url:
                raise ValueError("Missing required field: api.base_url")
            api_key = os.getenv('API_KEY', config_data.get('api', {}).get('api_key', ''))
            model = os.getenv('MODEL', config_data.get('api', {}).get('model', ''))
            if not model:
                raise ValueError("Missing required field: api.model")
            temperature = float(os.getenv('TEMPERATURE', config_data.get('api', {}).get('temperature', 0.8)))
            top_p = float(os.getenv('TOP_P', config_data.get('api', {}).get('top_p', 0.5)))
            video_path = os.getenv('VIDEO_PATH', config_data.get('input', {}).get('video_path', None))
            image_paths = config_data.get('input', {}).get('image_paths', []) or []
            interval = float(os.getenv('INTERVAL', config_data.get('processing', {}).get('interval', 3.5)))
            frames_per_interval = int(os.getenv('FRAMES_PER_INTERVAL', config_data.get('processing', {}).get('frames_per_interval', 4)))
            include_past_messages = os.getenv('INCLUDE_PAST_MESSAGES', str(config_data.get('processing', {}).get('include_past_messages', True))).lower() == 'true'
            max_frames_per_request = int(os.getenv('MAX_FRAMES_PER_REQUEST', config_data.get('processing', {}).get('max_frames_per_request', 7)))
            enable_until_here_happens = os.getenv('ENABLE_UNTIL_HERE_HAPPENS', str(config_data.get('processing', {}).get('enable_until_here_happens', False))).lower() == 'true'
            pixai_base_url = os.getenv('PIXAI_BASE_URL', config_data.get('pixai_base_url', ''))
            camera = os.getenv('CAMERA', str(config_data.get('camera', False))).lower() == 'true'
            show_window = os.getenv('SHOW_WINDOW', str(config_data.get('show_window', False))).lower() == 'true'
            process_fps = int(os.getenv('PROCESS_FPS', config_data.get('process_fps', 2)))

            camera_config = config_data.get('camera_config', {}) or {}
            if not isinstance(camera_config, dict):
                raise ValueError("camera_config must be a dictionary")
            camera_config = {
                'username': os.getenv('CAMERA_USERNAME', camera_config.get('username', 'admin')),
                'password': os.getenv('CAMERA_PASSWORD', camera_config.get('password', 'password')),
                'ip': os.getenv('CAMERA_IP', camera_config.get('ip', '192.168.0.10')),
                'port': os.getenv('CAMERA_PORT', camera_config.get('port', '554')),
                'path': os.getenv('CAMERA_PATH', camera_config.get('path', 'Streaming/Channels/101'))
            }

            rtsp_url_template = os.getenv('RTSP_URL', config_data.get('camera_config', {}).get('rtsp_url', 'rtsp://{username}:{password}@{ip}:{port}/{path}'))
            try:
                rtsp_url = rtsp_url_template.format(**camera_config)
            except KeyError as e:
                raise ValueError(f"Invalid RTSP URL template, missing key: {e}")
            except Exception as e:
                raise ValueError(f"Failed to format RTSP URL: {e}")

            master_server = config_data.get('master_server', {}) or {}
            if not isinstance(master_server, dict):
                raise ValueError("master_server must be a dictionary")
            master_server = {
                'base_url': os.getenv('MASTER_SERVER_BASE_URL', master_server.get('base_url', 'http://localhost:8000')),
                'stream_path': os.getenv('MASTER_SERVER_STREAM_PATH', master_server.get('stream_path', '/stream'))
            }

            return Config(
                api_base_url=api_base_url,
                api_key=api_key,
                model=model,
                temperature=temperature,
                top_p=top_p,
                video_path=video_path,
                image_paths=image_paths,
                interval=interval,
                frames_per_interval=frames_per_interval,
                include_past_messages=include_past_messages,
                enable_until_here_happens=enable_until_here_happens,
                pixai_base_url=pixai_base_url,
                camera=camera,
                show_window=show_window,
                camera_config=camera_config,
                rtsp_url=rtsp_url,
                process_fps=process_fps,
                max_frames_per_request=max_frames_per_request,
                master_server=master_server
            )
        except FileNotFoundError:
            raise ValueError(f"Config file {file_path} not found")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML syntax in {file_path}: {e}")
        except Exception as e:
            raise ValueError(f"Failed to load config from {file_path}: {str(e)}")

# Interface for image processing
class ImageProcessor(ABC):
    @abstractmethod
    async def to_base64(self, image: np.ndarray) -> str:
        pass

    @abstractmethod
    async def from_file(self, image_path: str) -> Optional[str]:
        pass

# Concrete image processor
class OpenCVImageProcessor(ImageProcessor):
    async def to_base64(self, image: np.ndarray) -> str:
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')

    async def from_file(self, image_path: str) -> Optional[str]:
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not read image file: {image_path}")
            return await self.to_base64(img)
        except Exception as e:
            print(f"Error reading image {image_path}: {e}")
            return None

# Interface for video frame extraction
class VideoFrameExtractor(ABC):
    @abstractmethod
    async def extract_frames(self, source: str, interval: float, frames_per_interval: int, interval_index: int, process_fps: int, is_rtsp: bool) -> List[np.ndarray]:
        pass

# Concrete video frame extractor
class OpenCVVideoFrameExtractor(VideoFrameExtractor):
    async def extract_frames(self, source: str, interval: float, frames_per_interval: int, interval_index: int, process_fps: int, is_rtsp: bool) -> List[np.ndarray]:
        try:
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                raise ValueError(f"Could not open video source: {source}")
            fps = cap.get(cv2.CAP_PROP_FPS) if not is_rtsp else process_fps
            if fps <= 0:
                fps = process_fps
            start_frame = int(interval_index * fps * interval)
            total_frames_in_interval = int(fps * interval)
            if frames_per_interval > total_frames_in_interval:
                frames_per_interval = total_frames_in_interval
            step = max(1, total_frames_in_interval // frames_per_interval) if frames_per_interval > 0 else 1

            async def read_frame(frame_pos: int) -> Optional[np.ndarray]:
                if not is_rtsp:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)
                ret, frame = cap.read()
                return frame if ret else None

            frames = []
            if is_rtsp:
                for _ in range(frames_per_interval):
                    frame = await read_frame(0)
                    if frame is not None:
                        frames.append(frame)
                    await asyncio.sleep(1.0 / process_fps)
            else:
                tasks = [read_frame(start_frame + i * step) for i in range(frames_per_interval)]
                results = await asyncio.gather(*[asyncio.create_task(t) for t in tasks], return_exceptions=True)
                for result in results:
                    if isinstance(result, np.ndarray):
                        frames.append(result)
            cap.release()
            return frames
        except Exception as e:
            print(f"Error extracting frames for interval {interval_index}: {e}")
            return []

# Interface for chat API client
class ChatAPIClient(ABC):
    @abstractmethod
    async def send_streaming_request(self, messages: List[Dict[str, Any]], index: int, timestamp: float, source_type: str, websocket: Optional[WebSocket] = None) -> Optional[str]:
        pass

    @abstractmethod
    async def send_narrator_request(self, messages: List[Dict[str, Any]], websocket: Optional[WebSocket] = None) -> Optional[str]:
        pass

# Concrete OpenAI-compatible chat client
class OpenAIChatClient(ChatAPIClient):
    def __init__(self, config: Config):
        try:
            self.client = AsyncOpenAI(
                api_key=config.api_key,
                base_url=config.api_base_url
            )
            self.model = config.model
            self.temperature = config.temperature
            self.top_p = config.top_p
            self.max_frames_per_request = config.max_frames_per_request
        except Exception as e:
            print(f"Failed to initialize AsyncOpenAI client: {e}")
            raise

    async def send_streaming_request(self, messages: List[Dict[str, Any]], index: int, timestamp: float, source_type: str, websocket: Optional[WebSocket] = None) -> Optional[str]:
        try:
            openai_messages = []
            for msg in messages:
                content = [{"type": "text", "text": msg["content"]}]
                if "images" in msg and msg["images"]:
                    images = msg["images"][:self.max_frames_per_request]
                    content.extend([{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}} for img in images])
                openai_messages.append({"role": msg["role"], "content": content})

            if websocket:
                await websocket.send_json({
                    "type": source_type.lower(),
                    "index": index,
                    "timestamp": timestamp,
                    "status": "sending"
                })
            print(f"\n[{source_type} {index} @ {timestamp:.2f}s] Sending request...")
            response_content = ""
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=True
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    if websocket:
                        await websocket.send_json({
                            "type": source_type.lower(),
                            "index": index,
                            "timestamp": timestamp,
                            "content": content
                        })
                    print(content, end='', flush=True)
                    response_content += content
            return response_content
        except Exception as e:
            if websocket:
                await websocket.send_json({
                    "type": "error",
                    "index": index,
                    "timestamp": timestamp,
                    "error": str(e.body if hasattr(e, 'body') else e)
                })
            print(f"\n[{source_type} {index} @ {timestamp:.2f}s] Request failed: {e.body if hasattr(e, 'body') else e}")
            return None
        finally:
            try:
                await self.client.aclose()
            except AttributeError as e:
                print(f"Warning: Failed to close AsyncOpenAI client: {e}")

    async def send_narrator_request(self, messages: List[Dict[str, Any]], websocket: Optional[WebSocket] = None) -> Optional[str]:
        try:
            openai_messages = []
            for msg in messages:
                content = [{"type": "text", "text": msg["content"]}]
                if "images" in msg and msg["images"]:
                    images = msg["images"][:self.max_frames_per_request]
                    content.extend([{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}} for img in images])
                openai_messages.append({"role": msg["role"], "content": content})
            openai_messages.append({
                "role": "user",
                "content": [{"type": "text", "text": "You are a narrator. Based on the sequence of frame and image descriptions provided, explain the events that happen as a cohesive story."}]
            })

            if websocket:
                await websocket.send_json({
                    "type": "narrator",
                    "status": "sending"
                })
            print("\n[Narrator] Sending request for summary...")
            response_content = ""
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=openai_messages,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=True
            )
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    if websocket:
                        await websocket.send_json({
                            "type": "narrator",
                            "content": content
                        })
                    print(content, end='', flush=True)
                    response_content += content
            return response_content
        except Exception as e:
            if websocket:
                await websocket.send_json({
                    "type": "error",
                    "error": str(e)
                })
            print(f"\n[Narrator] Request failed: {e}")
            return None
        finally:
            try:
                await self.client.aclose()
            except AttributeError as e:
                print(f"Warning: Failed to close AsyncOpenAI client: {e}")

# Main processor class
class VideoImageProcessor:
    def __init__(self, image_processor: ImageProcessor, video_extractor: VideoFrameExtractor, api_client: ChatAPIClient, config: Config):
        self.image_processor = image_processor
        self.video_extractor = video_extractor
        self.api_client = api_client
        self.config = config
        self.frames_per_interval = config.frames_per_interval
        self.interval = config.interval
        self.messages: List[Dict[str, Any]] = []
        self.latest_ai_response = None
        self.pixai_sender = PixaiEventSender(getattr(config, 'pixai_base_url', None))

    async def process_image(self, image_path: str, index: int, websocket: Optional[WebSocket] = None):
        base64_image = await self.image_processor.from_file(image_path)
        if base64_image:
            messages = self.messages if self.config.include_past_messages else []
            if not self.config.include_past_messages and self.config.enable_until_here_happens and self.latest_ai_response:
                messages.append({"role": "assistant", "content": self.latest_ai_response})
            messages.append({
                "role": "user",
                "content": f"What is happening in this image? (Image index: {index})",
                "images": [base64_image]
            })
            response_content = await self.api_client.send_streaming_request(messages, index, 0.00, "Image", websocket)
            if response_content:
                self.messages.append({"role": "assistant", "content": response_content})
                self.latest_ai_response = response_content
                events = self.pixai_sender.parse_events(response_content)
                if events:
                    self.pixai_sender.send_events(events)

    async def process_video(self, websocket: Optional[WebSocket] = None):
        source = self.config.rtsp_url if self.config.camera else self.config.video_path
        if not source:
            if websocket:
                await websocket.send_json({
                    "type": "error",
                    "error": "No valid video source (video_path or rtsp_url) provided"
                })
            print("No valid video source provided")
            return
        interval_index = 0
        while True:
            try:
                frames = await self.video_extractor.extract_frames(
                    source, self.interval, self.frames_per_interval, interval_index,
                    self.config.process_fps, self.config.camera
                )
                if not frames:
                    break
                base64_tasks = [self.image_processor.to_base64(frame) for frame in frames]
                base64_frames = await asyncio.gather(*base64_tasks)
                base64_frames = [f for f in base64_frames if f]
                if base64_frames:
                    timestamp = interval_index * self.interval
                    messages = self.messages if self.config.include_past_messages else []
                    if not self.config.include_past_messages and self.config.enable_until_here_happens and self.latest_ai_response:
                        messages.append({"role": "assistant", "content": self.latest_ai_response})
                    messages.append({
                        "role": "user",
                        "content": (
                            f"Explain what is happening in these images. They are sequential frames from our camera "
                            f"(Interval index: {interval_index}, time: {timestamp:.2f}s). "
                            f"but only Return your response in JSON Array format(without ```json you usually used for response of ui chatbot) with these properties: "
                            f"[{{'event_type', 'details', 'confidence', 'timestamp'}}]. "
                            f"Example: [{{\"event_type\": \"car_crash\", \"details\": \"Person detected\", \"confidence\": 0.95, \"timestamp\": 12.34}}]"
                            f"please details content and event_type in persian language"
                        ),
                        "images": base64_frames
                    })
                    response_content = await self.api_client.send_streaming_request(messages, interval_index, timestamp, "Interval", websocket)
                    if response_content:
                        self.messages.append({"role": "assistant", "content": response_content})
                        self.latest_ai_response = response_content
                        events = self.pixai_sender.parse_events(response_content)
                        if events:
                            self.pixai_sender.send_events(events)
                if self.config.show_window:
                    for frame in frames:
                        cv2.imshow("Frame", frame)
                        cv2.waitKey(1)
                await asyncio.sleep(self.interval)
                interval_index += 1
                if not self.config.camera:
                    cap = cv2.VideoCapture(source)
                    if cap.get(cv2.CAP_PROP_POS_FRAMES) >= cap.get(cv2.CAP_PROP_FRAME_COUNT):
                        cap.release()
                        break
                    cap.release()
            except Exception as e:
                if websocket:
                    await websocket.send_json({
                        "type": "error",
                        "index": interval_index,
                        "timestamp": interval_index * self.interval,
                        "error": str(e)
                    })
                print(f"Error processing interval {interval_index}: {e}")
                break
        if self.config.show_window:
            cv2.destroyAllWindows()

    async def narrate(self, websocket: Optional[WebSocket] = None):
        if self.messages:
            print("\n[Narrator] Sending request for summary...")
            await self.api_client.send_narrator_request(self.messages, websocket)

# FastAPI application
app = FastAPI(title="Video Streaming Analysis Server", version="1.0.0")

# Mount static files at /static
app.mount("/static", StaticFiles(directory="static", html=True), name="static")

# Serve index.html at root
@app.get("/")
async def get_index():
    return FileResponse(os.path.join("static", "index.html"))

# Optional: explicit route for /ui.html
@app.get("/ui.html")
async def get_ui():
    return FileResponse(os.path.join("static", "index.html"))

@app.websocket("/api/v1/{video_id:path}.mp4")
async def video_streaming_endpoint(websocket: WebSocket, video_id: str):
    await websocket.accept()
    try:
        config = Config.from_yaml("config.yaml")
        video_path = None
        if not config.camera:
            possible_paths = [
                f"{video_id}.mp4",
                os.path.join("videos", f"{video_id}.mp4"),
                config.video_path
            ]
            for path in possible_paths:
                if path and os.path.exists(path):
                    video_path = path
                    break
        else:
            video_path = config.rtsp_url

        if not video_path:
            await websocket.send_json({
                "type": "error",
                "error": f"Video source {video_id}.mp4 or RTSP URL not found"
            })
            return

        image_processor = OpenCVImageProcessor()
        video_extractor = OpenCVVideoFrameExtractor()
        api_client = OpenAIChatClient(config)
        processor = VideoImageProcessor(image_processor, video_extractor, api_client, config)

        await websocket.send_json({"type": "status", "message": f"Starting processing for {video_path}..."})
        print(f"Starting processing for {video_path}...")
        for idx, image_path in enumerate(config.image_paths):
            await processor.process_image(image_path, idx, websocket)
        if video_path:
            await processor.process_video(websocket)
        await processor.narrate(websocket)
        await websocket.send_json({"type": "status", "message": "Finished processing."})
        print("\nFinished processing.")
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        await websocket.send_json({"type": "error", "error": str(e)})
        print(f"An error occurred: {e}")
    finally:
        await websocket.close()

# Function to start background processing if camera is true
async def start_background_processing(config: Config):
    global background_task_running
    pixai_sender = PixaiEventSender(config.pixai_base_url)
    try:
        print(f"Background processing config: CAMERA={config.camera}, RTSP_URL={config.rtsp_url}")
        image_processor = OpenCVImageProcessor()
        video_extractor = OpenCVVideoFrameExtractor()
        api_client = OpenAIChatClient(config)
        processor = VideoImageProcessor(image_processor, video_extractor, api_client, config)
        print("Starting background RTSP processing...")
        background_task_running = True
        await processor.process_video(websocket=None)
        await processor.narrate(websocket=None)
    except Exception as e:
        background_task_running = False
        error_code = "rtsp_connection_failure" if "Could not open video source" in str(e) else "unknown"
        error_event = [{
            "event_type": "error_event",
            "details": f"خطا در پردازش پس‌زمینه RTSP: {str(e)}",  # Error in Persian
            "confidence": 0.0,
            "timestamp": time.time(),
            "camera_id": "1",
            "ai_engine_id": "1",
            "error_code": error_code
        }]
        print(f"Background processing failed: {e}")
        pixai_sender.send_events(error_event)  # Sends to PIXAI_BASE_URL/errors
        raise
    finally:
        background_task_running = False

# HTTP route to restart background processing
@app.get("/api/v1/restart_background")
async def restart_background_processing():
    global background_task_running, background_task
    config = Config.from_yaml("config.yaml")
    print(f"Restart request: CAMERA={config.camera}, Running={background_task_running}")
    if not config.camera:
        raise HTTPException(status_code=400, detail="Background processing is only available when CAMERA=true")
    if background_task_running:
        raise HTTPException(status_code=400, detail="Background processing is already running")
    background_task = asyncio.create_task(start_background_processing(config))
    print("Restarted background processing")
    return {"status": "Background processing restarted"}

# Run server
if __name__ == "__main__":
    config = Config.from_yaml("config.yaml")
    if config.camera:
        try:
            # Run background task in a separate event loop
            asyncio.run(start_background_processing(config))
        except Exception as e:
            print(f"Initial background processing failed: {e}")
    # Start FastAPI server
    uvicorn.run(app, host="0.0.0.0", port=8000)