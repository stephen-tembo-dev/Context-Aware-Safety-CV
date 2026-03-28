import threading
import time
import cv2
from google import genai
from google.genai import types
from PIL import Image
import json

class ContextAnalyzer:
    def __init__(self, api_key=None, analyze_interval=3.0):
        """
        Initializes the VLM analyzer threaded loop.
        :param api_key: Gemini API key. If None, it attempts to use os.environ['GEMINI_API_KEY']
        :param analyze_interval: Seconds between API requests.
        """
        self.api_key = api_key
        self.analyze_interval = analyze_interval
        
        try:
            if api_key:
                self.client = genai.Client(api_key=api_key)
            else:
                # Triggers OS Environment GEMINI_API_KEY sweep
                self.client = genai.Client()
        except Exception as e:
            print(f"Warning: Context Analyzer failed to init. Did you set GEMINI_API_KEY environment variable? Error: {e}")
            self.client = None

        self.latest_frame = None
        self.lock = threading.Lock()
        
        self.current_context = "Waiting for VLM analysis..."
        self.current_multiplier = 1.0
        self.is_running = False
        self.thread = None

    def start(self):
        if not self.client:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._analysis_loop, daemon=True)
        self.thread.start()

    def update_frame(self, frame):
        """Called safely from main video loop to replace the queued frame."""
        with self.lock:
            if frame is not None:
                self.latest_frame = frame.copy()

    def get_context(self):
        """Called safely from main video loop to get the latest VLM results."""
        with self.lock:
            return self.current_context, self.current_multiplier

    def stop(self):
        self.is_running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

    def _analysis_loop(self):
        while self.is_running:
            frame_to_analyze = None
            with self.lock:
                frame_to_analyze = self.latest_frame

            if frame_to_analyze is not None:
                try:
                    rgb_frame = cv2.cvtColor(frame_to_analyze, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb_frame)

                    prompt_text = (
                        "Analyze this image for abstract safety context involving people or children. "
                        "Describe the environment in 1 short sentence (e.g. 'A high altitude theme park coaster', 'A safe living room'). "
                        "Assign a 'danger_multiplier' from 1.0 (Totally safe) to 5.0 (Extreme Danger, e.g. cliff edges, rollercoasters, fire). "
                        "Return strictly JSON with keys 'description' (string) and 'danger_multiplier' (float)."
                    )

                    response = self.client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=[pil_img, prompt_text],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.2
                        )
                    )
                    
                    data = json.loads(response.text)
                    desc = data.get("description", "Unknown context")
                    mult = float(data.get("danger_multiplier", 1.0))
                    
                    with self.lock:
                        self.current_context = desc
                        self.current_multiplier = mult
                        
                except Exception as e:
                    # Show errors directly on the video feed UI
                    error_msg = str(e)
                    print(f"VLM Analysis Error: {error_msg}")
                    with self.lock:
                        # Truncate error for the UI so it fits
                        self.current_context = f"VLM Error: {error_msg[:60]}"
                        self.current_multiplier = 1.0
                
            time.sleep(self.analyze_interval)
