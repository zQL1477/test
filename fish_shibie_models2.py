import os
import paddlex as pdx
from paddlex import transforms as T

# 数据路径配置
data_dir = 'fish_image'
train_list = os.path.join(data_dir, 'train_list.txt')
val_list = os.path.join(data_dir, 'val_list.txt')
label_list = os.path.join(data_dir, 'labels.txt')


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


eval_transforms = T.Compose([
    T.ResizeByShort(short_size=320),
    T.CenterCrop(crop_size=224),
    T.Normalize()
])

train_dataset = pdx.datasets.ImageNet(
    data_dir=data_dir,
    file_list=train_list,
    label_list=label_list,
    transforms=train_transforms,
    shuffle=True
)

eval_dataset = pdx.datasets.ImageNet(
    data_dir=data_dir,
    file_list=val_list,
    label_list=label_list,
    transforms=eval_transforms,
    shuffle=False
)

# 初始化ResNet50_vd模型
num_classes = len(train_dataset.labels)
model = pdx.cls.ResNet50_vd(num_classes=num_classes)

# 训练参数配置
model.train(
    num_epochs=100,
    train_dataset=train_dataset,
    train_batch_size=32,
    eval_dataset=eval_dataset,
    learning_rate=0.001,
    lr_decay_epochs=[30, 60, 90],
    lr_decay_gamma=0.1,
    warmup_steps=500,
    warmup_start_lr=0.0001,
    save_interval_epochs=5,
    log_interval_steps=10,
    save_dir='output/resnet50_vd',
    pretrain_weights='IMAGENET',
    use_vdl=True,
    early_stop=True,
    early_stop_patience=15
)

print("\n========== 模型评估 ==========")
metrics = model.evaluate(
    eval_dataset=eval_dataset,
    batch_size=32
)
print(f"Top1 Accuracy: {metrics['acc1']:.4f}")
print(f"Top5 Accuracy: {metrics['acc5']:.4f}")

