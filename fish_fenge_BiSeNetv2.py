import os
import paddlex as pdx
from paddlex import transforms as T

# ==================== 数据路径配置 ====================
data_dir = 'fish_demo'
train_list = os.path.join(data_dir, 'train_list.txt')
val_list = os.path.join(data_dir, 'val_list.txt')
label_list = os.path.join(data_dir, 'labels.txt')

# ==================== 数据增强配置 ====================
INPUT_SIZE = (1024, 1024)
train_transforms = T.Compose([
    T.RandomHorizontalFlip(prob=0.5),
    T.RandomVerticalFlip(prob=0.3),
    T.RandomDistort(
        brightness_range=0.4,
        contrast_range=0.4,
        saturation_range=0.4
    ),
    T.RandomBlur(prob=0.2),
    T.RandomScaleAspect(min_scale=0.7),
    T.Resize(target_size=INPUT_SIZE),
    T.RandomCrop(crop_size=INPUT_SIZE),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transforms = T.Compose([
    T.Resize(target_size=INPUT_SIZE),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==================== 加载数据集 ====================
train_dataset = pdx.datasets.SegDataset(
    data_dir=data_dir,
    file_list=train_list,
    label_list=label_list,
    transforms=train_transforms,
    shuffle=True,
    num_workers=4
)

eval_dataset = pdx.datasets.SegDataset(
    data_dir=data_dir,
    file_list=val_list,
    label_list=label_list,
    transforms=eval_transforms,
    shuffle=False,
    num_workers=1
)

num_classes = len(train_dataset.labels)

model = pdx.seg.BiSeNetV2(
    num_classes=num_classes,
)

print("\n模型创建成功: BiSeNetV2")

# ==================== 训练配置 ====================
model.train(
    num_epochs=100,
    train_dataset=train_dataset,
    train_batch_size=4,
    eval_dataset=eval_dataset,
    learning_rate=0.0005,
    lr_decay_power=0.95,
    early_stop=True,
    early_stop_patience=25,
    save_interval_epochs=10,
    log_interval_steps=10,
    save_dir='output/BiSeNetV2_1',
    pretrain_weights='C://Users//11296//Downloads//gcsx//model_BN2.pdparams',
    use_vdl=True,
    resume_checkpoint=None,
)
