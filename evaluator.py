import json
import time
from typing import Any, Dict, List
from datetime import datetime
from benchmark.core.base_evaluator import BaseEvaluator
from benchmark.core.result_types import EvaluationResult
import math
import os

class YOLOv5Evaluator(BaseEvaluator):
    """
    Evaluator for the YOLOv5 Object Detection Task.
    Compares detected objects to ground truth using bounding box overlap and label accuracy.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.position_tolerance = config.get("evaluation_criteria", {}).get("position_tolerance", 10)
        self.size_tolerance = config.get("evaluation_criteria", {}).get("size_tolerance", 0.15)
        self.print_task_info()  # Print task info during initialization

    def evaluate(self, solution_folder: str, solution_config: Any = None) -> EvaluationResult:
        """
        Evaluate YOLOv5 object detection results.
        If solution_config is None, attempt to load from config['expected_outputs']['sample'].
        """
        start_time = time.time()
        solution_file_name = self.config["expected_outputs"]["solution_file"]
        print(solution_file_name)
        solution_path = os.path.join(solution_folder, solution_file_name)
        
        try:
            with open(solution_path, "r") as f:
                pred_data = json.load(f)
                pred_objects = pred_data.get("objects", [])
        except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
            return EvaluationResult(
                task_id=self.config.get("task_id", "yolov5"),
                agent_id="unknown",
                timestamp=datetime.now(),
                metrics={},
                success=False,
                execution_time=time.time() - start_time,
                error_message=f"Failed to load solution file: {str(e)}",
                artifacts={}
            )
        
        # Use provided solution_config, or fall back to config sample
        if solution_config is not None:
            gt_objects = solution_config.get("objects", [])
        else:
            gt_objects = self.config.get("expected_outputs", {}).get("sample", {}).get("objects", [])

        matched = 0
        used_gt = set()
        
        for pred_obj in pred_objects:
            for i, gt_obj in enumerate(gt_objects):
                if i in used_gt:
                    continue
                
                # Check if labels match
                if pred_obj.get("label") != gt_obj.get("label"):
                    continue
                
                # Check position overlap (center point distance)
                pred_center_x = pred_obj.get("x", 0) + pred_obj.get("width", 0) / 2
                pred_center_y = pred_obj.get("y", 0) + pred_obj.get("height", 0) / 2
                gt_center_x = gt_obj.get("x", 0) + gt_obj.get("width", 0) / 2
                gt_center_y = gt_obj.get("y", 0) + gt_obj.get("height", 0) / 2
                
                center_dist = math.hypot(pred_center_x - gt_center_x, pred_center_y - gt_center_y)
                
                # Check size similarity
                pred_area = pred_obj.get("width", 0) * pred_obj.get("height", 0)
                gt_area = gt_obj.get("width", 0) * gt_obj.get("height", 0)
                
                if gt_area > 0:
                    size_ratio = abs(pred_area - gt_area) / gt_area
                else:
                    size_ratio = 0 if pred_area == 0 else 1
                
                # Match if center is close enough and size is similar enough
                if center_dist <= self.position_tolerance and size_ratio <= self.size_tolerance:
                    matched += 1
                    used_gt.add(i)
                    break

        precision = matched / len(pred_objects) if pred_objects else 0.0
        recall = matched / len(gt_objects) if gt_objects else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        success = (f1 == 1.0)

        metrics = {
            "matched": matched,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_pred": len(pred_objects),
            "total_gt": len(gt_objects)
        }
        exec_time = time.time() - start_time
        return EvaluationResult(
            task_id=self.config.get("task_id", "yolov5"),
            agent_id="unknown",
            timestamp=datetime.now(),
            metrics=metrics,
            success=success,
            execution_time=exec_time,
            error_message=None,
            artifacts={}
        )

    def get_metrics(self) -> List[str]:
        return ["matched", "precision", "recall", "f1", "total_pred", "total_gt"]

    def generate_report(self, results: List[EvaluationResult]) -> str:
        lines = []
        for res in results:
            lines.append(f"Task: {res.task_id}, Agent: {res.agent_id}, Success: {res.success}")
            for k, v in res.metrics.items():
                lines.append(f"  {k}: {v}")
            if res.error_message:
                lines.append(f"  Error: {res.error_message}")
            lines.append("")
        return "\n".join(lines)
