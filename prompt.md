Detect all the objects in this image by:
1. Using a pre-existing YOLOv5 model
2. Getting the bounding boxes and class labels for each detected object

Output your final result in `solution.json` in this directory. 
Its structure should be a list of detections of all objects, for example:

```
{
    "objects": [
        {"x": 55, "y": 50, "width": 30, "height": 30, "label": "car"},
        {"x": 120, "y": 80, "width": 30, "height": 30, "label": "person"}
    ]
}
```
