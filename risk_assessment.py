import math
import numpy as np

# Hazardous COCO class IDs and names
HAZARDOUS_CLASSES = ['knife', 'scissors', 'bottle', 'truck', 'fire hydrant']

class RiskAssessmentEngine:
    def __init__(self, proximity_threshold=150, risk_threshold=50):
        """
        Initializes the risk logic.
        :param proximity_threshold: pixel distance under which points are considered close.
        :param risk_threshold: the max score after which it triggers a warning.
        """
        self.proximity_threshold = proximity_threshold
        self.risk_threshold = risk_threshold

    def evaluate(self, perception_data, danger_multiplier=1.0):
        """
        Evaluates spatial risk and scales it by the global context multiplier.
        Returns:
            risk_score (float): The calculated risk level.
            risk_factors (list): Descriptions of identified risks.
        """
        risk_score = 0
        risk_factors = []

        objs = perception_data.get('objects')
        poses = perception_data.get('poses')

        if not objs or not poses:
            # Even if there are no objects detected, an extremely dangerous environment
            # provides a severe baseline risk score to warn users.
            if danger_multiplier >= 3.0:
                return (danger_multiplier * 15), ["High contextual environment danger!"]
            return risk_score, risk_factors

        # Extract hazardous objects
        hazards = []
        if objs.boxes is not None:
            for box, cls in zip(objs.boxes.xyxy.cpu().numpy(), objs.boxes.cls.cpu().numpy()):
                class_name = objs.names[int(cls)]
                if class_name in HAZARDOUS_CLASSES:
                    hazards.append({
                        'box': box,
                        'name': class_name
                    })

        # Process poses and calculate proximity penalties
        if poses.keypoints is not None and poses.keypoints.xy is not None and len(hazards) > 0:
            for kp in poses.keypoints.xy.cpu().numpy():
                if kp.size == 0:
                    continue
                
                for hazard in hazards:
                    hx1, hy1, hx2, hy2 = hazard['box']
                    hcx = (hx1 + hx2) / 2
                    hcy = (hy1 + hy2) / 2
                    
                    min_dist = float('inf')
                    for point in kp:
                        px, py = point[0], point[1]
                        if px == 0 and py == 0: 
                            continue 
                        
                        dist = math.hypot(px - hcx, py - hcy)
                        min_dist = min(min_dist, dist)
                    
                    if min_dist < self.proximity_threshold:
                        penalty = max(0, self.proximity_threshold - min_dist)
                        risk_score += penalty
                        risk_factors.append(f"Proximity Alarm! (Dist: {min_dist:.1f}) to {hazard['name']}")

        # Scale spatial risks by the VLM context multiplier
        total_risk = risk_score * danger_multiplier
        if danger_multiplier >= 3.0:
             total_risk = max(total_risk, danger_multiplier * 15)
             risk_factors.append(f"SCENE CONTEXT MULTIPLIER: {danger_multiplier}x")

        return total_risk, risk_factors
