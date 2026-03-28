from ultralytics import YOLO

class PerceptionLayer:
    def __init__(self, obj_model_path='yolov8n.pt', pose_model_path='yolov8n-pose.pt'):
        """
        Initializes the perception layer with YOLOv8 object detection
        and YOLOv8 pose estimation models.
        """
        self.obj_model = YOLO(obj_model_path)
        self.pose_model = YOLO(pose_model_path)

    def process_frame(self, frame):
        """
        Processes a single BGR image frame.
        Returns a dictionary containing the raw YOLOv8 results.
        """
        # Run object detection
        obj_results = self.obj_model(frame, verbose=False)
        # Run pose estimation
        pose_results = self.pose_model(frame, verbose=False)
        
        return {
            'objects': obj_results[0] if obj_results else None,
            'poses': pose_results[0] if pose_results else None
        }
