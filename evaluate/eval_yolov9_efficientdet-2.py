#1、计算drop map
import os
import sys
import cv2

# 防死锁核心
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
cv2.setNumThreads(0)

import yaml
import glob
import shutil
import pandas as pd
import importlib.util
import gc
import torch

# 路径配置
yolov9_path = r"F:\FGSM\yolov9"
os.environ['PYTHONPATH'] = yolov9_path + os.pathsep + os.environ.get('PYTHONPATH', '')
if yolov9_path not in sys.path:
    sys.path.insert(0, yolov9_path)

val_script_path = os.path.join(yolov9_path, 'val_dual.py')

spec = importlib.util.spec_from_file_location("val", val_script_path)
val_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(val_module)
run_yolov9_validation = val_module.run

# ================= 配置区 =================
ATTACK_METHOD = "FGSM"
EPSILONS = ['4/255', '8/255', '16/255', '26/255', '32/255', '51/255', '64/255']

MODEL_PATH = r"F:\FGSM\yolov9\runs\train\SSDD\weights\best.pt"

ORIGINAL_IMAGE_DIR = r"D:\Official-SSDD-OPEN\datasets_SSDD\images\val2017"
ORIGINAL_LABEL_DIR = r"D:\Official-SSDD-OPEN\datasets_SSDD\labels\val2017"

ADVERSARIAL_BASE_DIR = r"F:\FGSM\output\SSDD"
OUTPUT_ROOT = r"F:\FGSM\output\SSDD\drop2"

ATTACK_TYPES = ["OnlyEff","OnlyYOLOv9","Half","MoreYOLOv9","MoreEff"]
# ==============================================

def run_evaluation(data_yaml_path, run_name):
    original_argv = sys.argv.copy()
    sys.argv = ['val.py', '--data', str(data_yaml_path), '--weights', str(MODEL_PATH), '--batch-size', '16', '--imgsz',
                '640', '--conf-thres', '0.001', '--iou-thres', '0.6', '--device', '0', '--workers', '0', '--single-cls',
                '--project', 'runs/val_yolov9_adv', '--name', str(run_name), '--exist-ok']
    try:
        if hasattr(val_module, 'parse_opt'): val_module.opt = val_module.parse_opt()
        results, _, _ = run_yolov9_validation(data=data_yaml_path, weights=MODEL_PATH, batch_size=16, imgsz=640,
                                              conf_thres=0.001, iou_thres=0.6, task='val', device='0', workers=0,
                                              single_cls=True, save_json=False, project='runs/val_yolov9_adv',
                                              name=run_name, exist_ok=True)
        return results[:5]
    except Exception as e:
        print(f"    [错误] 运行 {run_name} 评估出错: {e}", flush=True)
        return None, None, None, None
    finally:
        sys.argv = original_argv
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    print("=" * 60)
    print(f">>> 阶段一：提取 Baseline (原图) 基础检测指标 <<<", flush=True)

    baseline_yaml = 'temp_yolov9_baseline.yaml'
    with open(baseline_yaml, 'w') as f:
        yaml.dump({'path': ORIGINAL_IMAGE_DIR, 'train': ORIGINAL_IMAGE_DIR, 'val': ORIGINAL_IMAGE_DIR, 'nc': 1, 'names': {0: 'ship'}}, f)

    mp, mr, map50, map75, map_val = run_evaluation(baseline_yaml, 'baseline_original')

    baseline_map50 = map50 if map50 is not None else 0.0
    baseline_map75 = map75 if map75 is not None else 0.0
    baseline_map5095 = map_val if map_val is not None else 0.0

    baseline_f1 = 2 * (mp * mr) / (mp + mr + 1e-16) if mp is not None else 0.0

    print(
        f"\n[Baseline 完成] "
        f"mAP@0.5: {baseline_map50:.4f} | "
        f"mAP@0.5:0.95: {baseline_map5095:.4f}\n",
        flush=True
    )

    if os.path.exists(baseline_yaml): os.remove(baseline_yaml)

    print("=" * 60)
    print(f">>> 阶段二：开始批量对抗样本 mAP 评估 (不含 LPIPS) <<<", flush=True)

    for current_eps in EPSILONS:
        print(f"\n---> 当前正在评估 Epsilon: {current_eps} <---", flush=True)
        results_data = []

        results_data.append({
            'Dataset': 'Original (Baseline)',
            'P': round(mp if mp is not None else 0, 4),
            'R': round(mr if mr is not None else 0, 4),
            'F1-Score': round(baseline_f1, 4),

            'mAP@0.5': round(baseline_map50, 4),
            'mAP@0.75': round(baseline_map75, 4),
            'mAP@0.5:0.95': round(baseline_map5095, 4),

            'mAP@0.5_Drop': 0.0,
            'mAP@0.75_Drop': 0.0,
            'mAP@0.5:0.95_Drop': 0.0
        })

        safe_eps = current_eps.replace('/', '_')
        adversarial_root = os.path.join(ADVERSARIAL_BASE_DIR, f"epsilon_{safe_eps}_output_{ATTACK_METHOD}")
        temp_root = f'./temp_dataset_eval_yolov9_{ATTACK_METHOD}_eps{safe_eps}'
        os.makedirs(temp_root, exist_ok=True)

        try:
            for attack in ATTACK_TYPES:
                adv_dir = os.path.join(adversarial_root, attack)
                if not os.path.isdir(adv_dir): continue

                tmp_dir = os.path.join(temp_root, attack)
                img_dir, lbl_dir = os.path.join(tmp_dir, 'images'), os.path.join(tmp_dir, 'labels')
                os.makedirs(img_dir, exist_ok=True)
                os.makedirs(lbl_dir, exist_ok=True)

                count = 0
                for img_path in glob.glob(os.path.join(adv_dir, '*.*')):
                    base = os.path.basename(img_path)
                    label_path = os.path.join(ORIGINAL_LABEL_DIR, os.path.splitext(base)[0] + '.txt')
                    if os.path.exists(label_path):
                        shutil.copy2(img_path, os.path.join(img_dir, base))
                        shutil.copy2(label_path, os.path.join(lbl_dir, os.path.splitext(base)[0] + '.txt'))
                        count += 1

                if count == 0: continue

                data_yaml = os.path.join(tmp_dir, f'data_{attack}.yaml')
                with open(data_yaml, 'w') as f:
                    yaml.dump({'path': os.path.abspath(tmp_dir), 'train': 'images', 'val': 'images', 'nc': 1, 'names': {0: 'ship'}}, f)

                run_name = f'{attack}_adv_{ATTACK_METHOD}_eps{safe_eps}'
                eval_mp, eval_mr, eval_map50, eval_map75, eval_map5095 = run_evaluation(data_yaml, run_name)

                if eval_map50 is not None:
                    adv_f1 = 2 * (eval_mp * eval_mr) / (eval_mp + eval_mr + 1e-16)

                    map50_drop = baseline_map50 - eval_map50
                    map75_drop = baseline_map75 - eval_map75 if eval_map75 is not None else 0.0
                    map5095_drop = baseline_map5095 - eval_map5095 if eval_map5095 is not None else 0.0

                    results_data.append({
                        'Dataset': attack,
                        'P': round(eval_mp, 4),
                        'R': round(eval_mr, 4),
                        'F1-Score': round(adv_f1, 4),

                        'mAP@0.5': round(eval_map50, 4),
                        'mAP@0.75': round(eval_map75 if eval_map75 is not None else 0.0, 4),
                        'mAP@0.5:0.95': round(eval_map5095 if eval_map5095 is not None else 0.0, 4),

                        'mAP@0.5_Drop': round(map50_drop, 4),
                        'mAP@0.75_Drop': round(map75_drop, 4),
                        'mAP@0.5:0.95_Drop': round(map5095_drop, 4)
                    })

                    print(
                        f"  [{attack}] "
                        f"mAP@0.5: {eval_map50:.4f} | Drop: {map50_drop:.4f} || "
                        f"mAP@0.5:0.95: {eval_map5095:.4f} | Drop: {map5095_drop:.4f}",
                        flush=True
                    )

        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

        if len(results_data) > 1:
            df = pd.DataFrame(results_data)
            csv_path = os.path.join(OUTPUT_ROOT, f'{ATTACK_METHOD.lower()}_epsilon_{safe_eps}_evaluation_results.csv')
            df.to_csv(csv_path, index=False)
            print(f"  --> Epsilon {current_eps} mAP 评估完成，CSV已保存\n", flush=True)

    print("\n纯 mAP 评估流水线执行完毕！")

if __name__ == '__main__':
    main()