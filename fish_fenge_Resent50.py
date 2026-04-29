# -*- coding: utf-8 -*-
import os
import paddlex as pdx
from paddlex import transforms as T


data_dir = 'fish_demo'
train_list = os.path.join(data_dir, 'train_list.txt')
val_list = os.path.join(data_dir, 'val_list.txt')
label_list = os.path.join(data_dir, 'labels.txt')


# 训练集数据增强
INPUT_SIZE = (512, 512)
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

# 验证集数据预处理
eval_transforms = T.Compose([
    T.Resize(target_size=INPUT_SIZE),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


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

print("=" * 60)
print("数据集信息:")
print(f"训练样本数: {len(train_dataset)}")
print(f"验证样本数: {len(eval_dataset)}")
print(f"类别数量: {len(train_dataset.labels)}")
print(f"类别标签: {train_dataset.labels}")
print("=" * 60)


num_classes = len(train_dataset.labels)


model = pdx.seg.DeepLabV3P(
    num_classes=num_classes,
    backbone='ResNet50_vd',
    output_stride=16,
)

print("\n模型创建成功")
print("=" * 60)

print("\n开始训练...")
model.train(
    num_epochs=100,
    train_dataset=train_dataset,
    train_batch_size=4,
    eval_dataset=eval_dataset,
    learning_rate=0.001,
    lr_decay_power=0.90,
    early_stop=True,
    early_stop_patience=15,
    save_interval_epochs=10,
    log_interval_steps=10,
    save_dir='output/deeplabv3p_resnet50_vd',
    pretrain_weights="C://Users//11296//Downloads//gcsx//model.pdparams",
    use_vdl=True,
    resume_checkpoint=None,
)

print("\n训练完成!")
print("=" * 60)

print("\n开始模型评估...")
metrics = model.evaluate(
    eval_dataset=eval_dataset,
    batch_size=1,
    return_details=True
)

print("\n评估结果:")
print("=" * 60)
print(f"mIoU (平均交并比): {metrics['miou']:.4f}")
print(f"Accuracy (像素准确率): {metrics['acc']:.4f}")
print(f"Kappa (Kappa系数): {metrics['kappa']:.4f}")
print("=" * 60)
