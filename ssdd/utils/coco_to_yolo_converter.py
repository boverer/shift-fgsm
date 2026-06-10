import json
import os

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[2] / 2.0) * dw
    y = (box[1] + box[3] / 2.0) * dh
    w = box[2] * dw
    h = box[3] * dh
    return (x, y, w, h)

def convert_annotation(json_file, output_dir):
    with open(json_file, 'r') as f:
        data = json.load(f)
    for item in data['annotations']:
        image_id = item['image_id']
        bbox = item['bbox']
        category_id = item['category_id']
        image_info = next(img for img in data['images'] if img['id'] == image_id)
        size = (image_info['width'], image_info['height'])
        yolo_bbox = convert(size, bbox)
        # 使用图片文件名而不是ID
        image_filename = os.path.splitext(image_info['file_name'])[0]
        with open(os.path.join(output_dir, f"{image_filename}.txt"), 'a') as out_file:
            out_file.write(f"{category_id} " + " ".join([str(a) for a in yolo_bbox]) + '\n')

json_file = r'D:\Official-SSDD-OPEN\BBox_SSDD\coco_style\annotations\train.json'
output_dir = r'D:\Official-SSDD-OPEN\BBox_SSDD\coco_style\out_yolov'
convert_annotation(json_file, output_dir)
