无人机车辆识别数据集 18524 张，目标检测，包含YOLO/VOC格式标注。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1fe34c204634470eb4e4f5d96567efdd.png)

数据集中包含10种分类：names: ['boat', 'camping car', 'car', 'motorcycle', 'other', 'pickup', 'plane', 'tractor', 'truck', 'van']。船'，'野营车'，'汽车'，'摩托车'，'其他'，'皮卡'，'飞机'等![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ee66b44d20834eecb2087e47a223f335.png)


数据集来自国内外图片网站、无人机航拍视频截图；可用于无人机车辆分类检测、监控车辆分类检测等。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/adf1b16bab61450fb09e74cedb3d4d0c.png)


检测场景为街道、高速公路、停车场、产业园区内等有车辆行驶的场景，可用于智慧交通监管等，服务于道路车辆监管、车流量管控、道路拥塞控制、车辆分类别限流等![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4454db26fbdc4419ad338c733f7a0260.png)
细化如何使用无人机车辆识别数据集进行目标检测，并提供详细的步骤和代码示例。

### 1. 数据集准备

#### 1.1. 数据集结构
确保你的数据集按照以下结构组织：

```
vehicle_detection/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

#### 1.2. 创建数据配置文件 (`data.yaml`)

```yaml
train: ./vehicle_detection/images/train
val: ./vehicle_detection/images/val
test: ./vehicle_detection/images/test

nc: 10  # 类别数量（10类）
names: ['boat', 'camping car', 'car', 'motorcycle', 'other', 'pickup', 'plane', 'tractor', 'truck', 'van']  # 类别名称

# 下载数据集
download: ''
```

### 2. 安装YOLOv8
确保你已经安装了YOLOv8。YOLOv8是YOLO系列的最新版本，可以从Ultralytics的GitHub仓库中获取。

```bash
git clone https://github.com/ultralytics/yolov8.git
cd yolov8
pip install -r requirements.txt
```

### 3. 训练模型

#### 3.1. 配置训练
使用YOLOv8进行无人机车辆检测。以下是一个示例命令：

```bash
python train.py --data ./vehicle_detection/data.yaml --img 640 --batch 16 --epochs 100 --name yolov8_custom_vehicle_detection --weights yolov8s.pt
```

### 4. 评估模型

#### 4.1. 运行评估
在验证集上评估训练好的模型：

```bash
python val.py --data ./vehicle_detection/data.yaml --weights runs/train/yolov8_custom_vehicle_detection/weights/best.pt
```

#### 4.2. 可视化结果
你可以使用`val`命令的`--save`标志来可视化结果：

```bash
python val.py --data ./vehicle_detection/data.yaml --weights runs/train/yolov8_custom_vehicle_detection/weights/best.pt --save
```

### 5. 示例代码

#### 5.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./vehicle_detection/images/train', './vehicle_detection/images/train_resized')
resize_images('./vehicle_detection/images/val', './vehicle_detection/images/val_resized')
resize_images('./vehicle_detection/images/test', './vehicle_detection/images/test_resized')
```

#### 5.2. 训练模型
```python
import torch

# 确保YOLOv8路径正确
YOLO_PATH = 'path/to/yolov8'

# 加载YOLOv8模型
model = torch.hub.load(YOLO_PATH, 'custom', path='runs/train/yolov8_custom_vehicle_detection/weights/best.pt')

# 训练模型
model.train()
model.fit(data='vehicle_detection/data.yaml', imgsz=640, batch=16, epochs=100)
```

#### 5.3. 评估模型
```python
# 加载训练好的模型
model = torch.hub.load(YOLO_PATH, 'custom', path='runs/train/yolov8_custom_vehicle_detection/weights/best.pt')

# 评估模型
results = model.val(data='vehicle_detection/data.yaml', weights='runs/train/yolov8_custom_vehicle_detection/weights/best.pt', save=True)
print(results.metrics)
```

### 6. 其他建议

- **数据增强**：使用数据增强技术来提高模型的鲁棒性。YOLOv8支持多种数据增强方法，如翻转、旋转、裁剪等。
- **模型集成**：集成多个模型以提高性能。
- **模型量化**：量化模型以适应边缘设备。

### 7. 示例代码

#### 7.1. 数据预处理示例
```python
import cv2
import os

def resize_images(input_dir, output_dir, size=(640, 640)):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.jpg', '.png', '.jpeg')):
            img_path = os.path.join(input_dir, filename)
            img = cv2.imread(img_path)
            img_resized = cv2.resize(img, size)
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, img_resized)

# 示例用法
resize_images('./vehicle_detection/images/train', './vehicle_detection/images/train_resized')
resize_images('./vehicle_detection/images/val', './vehicle_detection/images/val_resized')
resize_images('./vehicle_detection/images/test', './vehicle_detection/images/test_resized')
```

### 8. 运行和调试

确保你的环境配置正确，并且所有依赖项都已安装。运行模型训练和评估时，确保模型文件路径正确，并且数据集路径正确。


