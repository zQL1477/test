import os
import paddlex as pdx
from paddlex import transforms as T
import paddle


# ==================== 自定义注意力模块 ====================
class ChannelAttention(paddle.nn.Layer):

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = paddle.nn.AdaptiveAvgPool2D(1)
        self.max_pool = paddle.nn.AdaptiveMaxPool2D(1)

        self.fc = paddle.nn.Sequential(
            paddle.nn.Conv2D(channels, channels // reduction, 1, bias_attr=False),
            paddle.nn.ReLU(),
            paddle.nn.Conv2D(channels // reduction, channels, 1, bias_attr=False)
        )
        self.sigmoid = paddle.nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttention(paddle.nn.Layer):


    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = paddle.nn.Conv2D(2, 1, kernel_size, padding=padding, bias_attr=False)
        self.sigmoid = paddle.nn.Sigmoid()

    def forward(self, x):
        avg_out = paddle.mean(x, axis=1, keepdim=True)
        max_out = paddle.max(x, axis=1, keepdim=True)
        out = paddle.concat([avg_out, max_out], axis=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class CBAM(paddle.nn.Layer):


    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ==================== 添加注意力机制到DeepLabv3p ====================
def add_attention_to_deeplabv3p(model, attention_positions=['decoder']):

    # 在decoder部分添加注意力
    if 'decoder' in attention_positions and hasattr(model.net, 'decoder'):
        # 获取decoder的输出通道数
        decoder = model.net.decoder
        if hasattr(decoder, 'conv_bn_relu1'):
            out_channels = decoder.conv_bn_relu1._conv.out_channels
            # 在decoder后添加CBAM
            decoder.attention = CBAM(out_channels, reduction=16)
            # 重写decoder的forward方法
            original_forward = decoder.forward

            def new_forward(self, x, low_level_feat):
                x = original_forward(x, low_level_feat)
                if hasattr(self, 'attention'):
                    x = self.attention(x)
                return x

            decoder.forward = new_forward.__get__(decoder, decoder.__class__)

    # 在ASPP模块添加注意力
    if 'aspp' in attention_positions and hasattr(model.net, 'aspp'):
        aspp = model.net.aspp
        if hasattr(aspp, 'conv_bn_relu'):
            out_channels = aspp.conv_bn_relu._conv.out_channels
            aspp.attention = CBAM(out_channels, reduction=16)

            # 重写ASPP的forward方法
            original_forward = aspp.forward

            def new_forward(self, x):
                x = original_forward(x)
                if hasattr(self, 'attention'):
                    x = self.attention(x)
                return x

            aspp.forward = new_forward.__get__(aspp, aspp.__class__)

    return model


# ==================== 数据路径配置 ====================
data_dir = 'fish_demo'
train_list = os.path.join(data_dir, 'train_list.txt')
val_list = os.path.join(data_dir, 'val_list.txt')
label_list = os.path.join(data_dir, 'labels.txt')

INPUT_SIZE = (512, 512)
train_transforms = T.Compose([
    T.RandomHorizontalFlip(prob=0.5),  # 随机水平翻转
    T.RandomVerticalFlip(prob=0.3),  # 随机垂直翻转
    T.RandomDistort(  # 随机颜色变换
        brightness_range=0.3,
        contrast_range=0.3,
        saturation_range=0.3
    ),
    T.RandomBlur(prob=0.3),  # 随机模糊
    T.Resize(target_size=INPUT_SIZE),  # 统一大小
    T.RandomCrop(crop_size=INPUT_SIZE),  # 随机裁剪
    T.Normalize(  # 归一化
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transforms = T.Compose([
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
    shuffle=True
)

val_dataset = pdx.datasets.SegDataset(
    data_dir=data_dir,
    file_list=val_list,
    label_list=label_list,
    transforms=val_transforms,
    shuffle=False
)

print(f"训练样本数: {len(train_dataset)}")
print(f"验证样本数: {len(val_dataset)}")
print(f"类别数: {len(train_dataset.labels)}")

num_classes = len(train_dataset.labels)

model = pdx.seg.DeepLabV3P(
    num_classes=len(train_dataset.labels),
    backbone='ResNet50_vd',
    output_stride=16,


)
print("\nDeepLabv3p模型创建成功!")

# ==================== 添加注意力机制 ====================
model = add_attention_to_deeplabv3p(
    model,
    attention_positions=['decoder', 'aspp']
)

print("已添加注意力机制到模型!")

# ==================== 训练参数配置 ====================
model.train(
    num_epochs=100,
    train_dataset=train_dataset,
    train_batch_size=4,
    eval_dataset=val_dataset,
    learning_rate=0.001,
    lr_decay_power=0.9,
    save_interval_epochs=5,
    log_interval_steps=10,
    save_dir='output/deeplabv3p_resnet50_vd_cbam',
    #Pascal VOC
    pretrain_weights='C://Users//11296//Downloads//gcsx//model.pdparams',
    use_vdl=True,  # 使用VisualDL


)

# ==================== 模型评估 ====================
print("\n开始模型评估...")
metrics = model.evaluate(
    eval_dataset=val_dataset,
    batch_size=1,
    return_details=True
)

print("\n评估结果:")
print(f"mIoU: {metrics['miou']:.4f}")
print(f"准确率: {metrics['acc']:.4f}")
print(f"Kappa系数: {metrics['kappa']:.4f}")

