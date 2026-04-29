import os
import paddlex as pdx
from paddlex import transforms as T

# 数据路径配置
data_dir = 'fish_image'
train_list = os.path.join(data_dir, 'train_list.txt')
val_list = os.path.join(data_dir, 'val_list.txt')
label_list = os.path.join(data_dir, 'labels.txt')

# 数据增强
train_transforms = T.Compose([
    T.ResizeByShort(short_size=320),
    T.RandomCrop(crop_size=224),
    T.RandomHorizontalFlip(prob=0.5),
    T.RandomVerticalFlip(prob=0.3),
    T.RandomDistort(brightness_range=0.4,
                   contrast_range=0.4,
                   saturation_range=0.4,
                   hue_range=10),
    T.RandomBlur(prob=0.1),
    T.Normalize()
])

# 定义验证数据预处理
eval_transforms = T.Compose([
    T.ResizeByShort(short_size=320),  # 与训练集保持一致
    T.CenterCrop(crop_size=224),
    T.Normalize()
])

# 加载训练数据集
train_dataset = pdx.datasets.ImageNet(
    data_dir=data_dir,
    file_list=train_list,
    label_list=label_list,
    transforms=train_transforms,
    shuffle=True
)

# 加载验证数据集
eval_dataset = pdx.datasets.ImageNet(
    data_dir=data_dir,
    file_list=val_list,
    label_list=label_list,
    transforms=eval_transforms,
    shuffle=False
)

# 🔥 初始化DenseNet121模型（主要修改在这里）
num_classes = len(train_dataset.labels)
model = pdx.cls.DenseNet121(num_classes=num_classes)  # ← 改为DenseNet121

print(f"📊 训练类别数: {num_classes}")
print(f"📊 训练样本数: {len(train_dataset)}")
print(f"📊 验证样本数: {len(eval_dataset)}")
print(f"🎯 使用模型: DenseNet121")

# 训练参数配置（融合warmup和early_stop策略）
model.train(
    num_epochs=100,
    train_dataset=train_dataset,
    train_batch_size=16,  # 使用较小batch_size，更稳定
    eval_dataset=eval_dataset,
    learning_rate=0.001,
    lr_decay_epochs=[30, 60, 90],
    lr_decay_gamma=0.1,
    warmup_steps=500,  # 学习率预热，前500步逐渐提升
    warmup_start_lr=0.0001,  # 预热起始学习率
    save_interval_epochs=5,
    log_interval_steps=10,
    save_dir='output/densenet121',  # 🔥 修改保存路径
    pretrain_weights='IMAGENET',
    use_vdl=True,
    early_stop=True,  # 启用早停
    early_stop_patience=15  # 15轮无提升则停止
)

# 模型评估
print("\n========== 模型评估 ==========")
metrics = model.evaluate(
    eval_dataset=eval_dataset,
    batch_size=16
)
print(f"Top1 Accuracy: {metrics['acc1']:.4f}")
print(f"Top5 Accuracy: {metrics['acc5']:.4f}")

print("\n✅ 训练完成!")
print(f"📁 模型保存路径: output/densenet121")