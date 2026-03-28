import cv2
import argparse
import sys
import numpy as np
import urllib.request
from perception import PerceptionLayer
from risk_assessment import RiskAssessmentEngine
from context_analyzer import ContextAnalyzer

def main():
    parser = argparse.ArgumentParser(description="Child Safety Risk Detection")
    parser.add_argument('--source', type=str, default='0', 
                        help='Video source: 0 for webcam, or an IP/URL (e.g. from an IP Webcam phone app).')
    args = parser.parse_args()

    # Handle string-based numbers (e.g. "0" for webcam)
    source_str = args.source
    if source_str.isdigit():
        video_source = int(source_str)
    else:
        video_source = source_str

    print(f"Opening video source: {video_source}")
    
    # Check if the source is a youtube URL
    if isinstance(video_source, str) and ("youtube.com" in video_source or "youtu.be" in video_source):
        print("YouTube URL detected. Downloading temporary copy to bypass JS/TLS errors...")
        try:
            import yt_dlp
            import os
            
            temp_filename = "temp_youtube_video.mp4"
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
                
            # Ask yt-dlp to download the video instead of streaming it
            ydl_opts = {
                'format': 'best[ext=mp4]', 
                'outtmpl': temp_filename,
                'quiet': False
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_source])
                
            video_source = temp_filename
        except ImportError:
            print("Please run: pip install yt-dlp")
            sys.exit(1)
        except Exception as e:
            print(f"Failed to download YouTube video: {e}")
            sys.exit(1)

    # We will use OpenCV for normal streams, and urllib for robust snapshot fetching
    use_urllib = isinstance(video_source, str) and video_source.endswith("shot.jpg")
    cap = None
    
    if not use_urllib:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            print("Please check your camera connections or your IP webcam URL.")
            sys.exit(1)

    print("Loading models... (this may take a moment and download weights on first run)")
    perception = PerceptionLayer(obj_model_path='yolov8n.pt', pose_model_path='yolov8n-pose.pt')
    risk_engine = RiskAssessmentEngine(proximity_threshold=150)
    
    print("Initializing Google Gemini Context Analyzer...")
    context_analyzer = ContextAnalyzer()
    context_analyzer.start()

    print("System active! Press 'q' to quit the stream window.")

    while True:
        if use_urllib:
            try:
                resp = urllib.request.urlopen(video_source, timeout=5)
                img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
                frame = cv2.imdecode(img_array, -1)
                ret = frame is not None
            except Exception as e:
                print(f"Network error fetching snapshot: {e}")
                ret = False
        else:
            ret, frame = cap.read()
            
        if not ret:
            print("Stream ended or disrupted. Trying again in 1s..." if use_urllib else "Stream ended or disrupted.")
            if use_urllib:
                cv2.waitKey(1000)
                continue
            else:
                break

        # Pass frame to background Context Analyzer
        context_analyzer.update_frame(frame)
        ctx_desc, ctx_mult = context_analyzer.get_context()

        # Perception
        data = perception.process_frame(frame)
        
        # Risk Evaluation
        score, factors = risk_engine.evaluate(data, danger_multiplier=ctx_mult)

        # Draw overlays
        annotated_frame = frame.copy()

        # Let YOLO plot the object bounding boxes
        if data['objects'] is not None:
            # Plot only handles its internal detections
            annotated_frame = data['objects'].plot(img=annotated_frame)

        # Let YOLO plot pose keypoints and skeletons
        if data['poses'] is not None:
            annotated_frame = data['poses'].plot(img=annotated_frame)

        # Render UI
        cv2.rectangle(annotated_frame, (0, 0), (annotated_frame.shape[1], 100), (0, 0, 0), -1)
        cv2.putText(annotated_frame, f"Context: {ctx_desc}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Threat Multiplier: {ctx_mult}x", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        # Render Risk info
        alert_color = (0, 0, 255) if score > risk_engine.risk_threshold else (0, 255, 0)
        cv2.putText(annotated_frame, f"Risk Score: {int(score)}", (30, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, alert_color, 2)
        
        y_offset = 180
        for idx, factor in enumerate(factors[:5]): # Up to top 5 factors
            cv2.putText(annotated_frame, f"- {factor}", (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            y_offset += 30

        if score > risk_engine.risk_threshold:
            cv2.putText(annotated_frame, "WARNING: UNSAFE CONDITIONS!", (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        cv2.imshow("Child Safety System Stream", annotated_frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    context_analyzer.stop()
    if cap:
        cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
