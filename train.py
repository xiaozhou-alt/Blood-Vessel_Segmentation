import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import random
from torch.nn import functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

# 设置随机种子以确保可重复性
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 数据路径配置
data_path = "/kaggle/input/fivesblood-vessel"
train_image_dir = os.path.join(data_path, "train/Original")
train_mask_dir = os.path.join(data_path, "train/Ground truth")
test_image_dir = os.path.join(data_path, "test/Original")
test_mask_dir = os.path.join(data_path, "test/Ground truth")

# 自定义数据集类
class FIVESDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None, img_size=(512, 512)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.img_size = img_size
        self.image_files = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        self.preprocess = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.mask_preprocess = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor()
        ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        image = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        image = self.preprocess(image)
        mask = self.mask_preprocess(mask)
        mask = (mask > 0.5).float()
        
        return image, mask, img_name

# TransUNet 核心组件
class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class PatchEmbedding(nn.Module):
    """将图像分割为补丁并进行嵌入"""
    def __init__(self, image_size, patch_size, in_channels, embed_dim):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size),
            Rearrange('b c h w -> b (h w) c'),
        )
        
        # 可学习的位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, x):
        b, c, h, w = x.shape
        x = self.proj(x)  # (b, num_patches, embed_dim)
        
        # 添加分类令牌
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        x = torch.cat([cls_tokens, x], dim=1)  # (b, num_patches + 1, embed_dim)
        
        # 添加位置编码
        x += self.pos_embedding
        
        return x

class MultiHeadAttention(nn.Module):
    """多头自注意力机制"""
    def __init__(self, dim, num_heads, dropout=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        assert self.head_dim * num_heads == dim, "嵌入维度必须能被头数整除"
        
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, c = x.shape
        
        # 计算Q、K、V
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        # 应用注意力
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        
        return out

class TransformerEncoder(nn.Module):
    """Transformer编码器块"""
    def __init__(self, dim, num_heads, mlp_dim, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Up(nn.Module):
    """上采样模块"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            # 关键修复：确保中间通道数与输入通道数匹配
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        # 输入大小可能不匹配，进行调整
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return torch.sigmoid(self.conv(x))

# TransUNet 模型 - 完全匹配的通道设计
class TransUNet(nn.Module):
    def __init__(self, 
                 img_size=512, 
                 patch_size=16, 
                 in_channels=3, 
                 out_channels=1, 
                 # 关键调整：确保embed_dim与最高级特征通道数匹配
                 embed_dim=512,  
                 num_heads=8,    
                 mlp_dim=2048,   
                 num_layers=6,   # 适度减少层数，提高稳定性
                 # 特征通道设计：保持逐级翻倍的规律
                 features=[64, 128, 256, 512]):  
        super(TransUNet, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
        # 卷积编码器（用于生成跳跃连接特征）
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[0], features[1])
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[1], features[2])
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(features[2], features[3])
        )
        
        # Transformer 编码器 - 输入是最高级特征
        self.patch_embed = PatchEmbedding(
            image_size=img_size//8,  # 经过3次下采样后: 512 -> 64
            patch_size=patch_size//8,  # 16 -> 2
            in_channels=features[3],  # 输入通道是最高级特征通道数
            embed_dim=embed_dim  # 确保与最高级特征通道数匹配
        )
        
        self.transformer_encoders = nn.ModuleList([
            TransformerEncoder(embed_dim, num_heads, mlp_dim)
            for _ in range(num_layers)
        ])
        
        # 卷积解码器 - 精确计算每个阶段的输入通道数
        # up1输入: features[3](transformer输出) + features[2](编码器特征)
        self.up1 = Up(features[3] + features[2], features[2])
        # up2输入: features[2] + features[1]
        self.up2 = Up(features[2] + features[1], features[1])
        # up3输入: features[1] + features[0]
        self.up3 = Up(features[1] + features[0], features[0])
        self.outc = OutConv(features[0], out_channels)
        
        # 确保Transformer输出通道与最高级特征通道匹配
        self.transformer_conv = nn.Conv2d(
            embed_dim, 
            features[3], 
            kernel_size=3, 
            padding=1
        )

    def forward(self, x):
        # 卷积编码器前向传播（跟踪通道数变化）
        x1 = self.inc(x)          # (b, 64, 512, 512)
        x2 = self.down1(x1)       # (b, 128, 256, 256)
        x3 = self.down2(x2)       # (b, 256, 128, 128)
        x4 = self.down3(x3)       # (b, 512, 64, 64)
        
        # Transformer 编码器处理
        transformer_input = self.patch_embed(x4)  # (b, num_patches + 1, 512)
        
        for encoder in self.transformer_encoders:
            transformer_input = encoder(transformer_input)
        
        # 移除分类令牌并重塑为特征图
        transformer_output = transformer_input[:, 1:, :]  # (b, num_patches, 512)
        h = w = self.img_size // 8 // (self.patch_size // 8)  # 512//8=64, 16//8=2, 64//2=32
        transformer_output = rearrange(transformer_output, 'b (h w) c -> b c h w', h=h, w=w)
        
        # 转换为与x4相同通道数的特征图 (512)
        transformer_output = self.transformer_conv(transformer_output)  # (b, 512, 32, 32)
        
        # 解码器前向传播（每个步骤都检查通道数）
        # x3(256) + transformer_output(512) = 768 输入到up1
        x = self.up1(transformer_output, x3)  # (b, 256, 64, 64)
        # x2(128) + 上一步输出(256) = 384 输入到up2
        x = self.up2(x, x2)                   # (b, 128, 128, 128)
        # x1(64) + 上一步输出(128) = 192 输入到up3
        x = self.up3(x, x1)                   # (b, 64, 256, 256)
        
        # 输出分割结果
        logits = self.outc(x)  # (b, 1, 512, 512)
        
        return logits

# 早停机制类
class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0.005, path='/kaggle/working/checkpoint.pt'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_iou_max = -np.Inf  # IoU越大越好，初始化为负无穷
        self.delta = delta
        self.path = path
    
    def __call__(self, val_iou, model):
        score = val_iou  # IoU直接作为分数，越大越好
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_iou, model)
        elif score < self.best_score + self.delta:
            # IoU没有提升超过delta
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            # IoU提升，保存模型
            self.best_score = score
            self.save_checkpoint(val_iou, model)
            self.counter = 0
    
    def save_checkpoint(self, val_iou, model):
        if self.verbose:
            print(f'Validation IoU increased ({self.val_iou_max:.6f} --> {val_iou:.6f}). Saving model...')
        torch.save(model.state_dict(), self.path)
        self.val_iou_max = val_iou

# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=100):
    train_losses = []
    val_losses = []
    val_iou_scores = []
    
    # 早停机制现在基于IoU
    early_stopping = EarlyStopping(patience=15, verbose=True, path='/kaggle/working/best_model.pth')
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        
        for images, masks, _ in train_bar:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            train_bar.set_postfix(loss=loss.item())
        
        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        model.eval()
        val_loss = 0.0
        iou_scores = []
        val_bar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
        
        with torch.no_grad():
            for images, masks, _ in val_bar:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
                preds = (outputs > 0.5).float()
                iou = calculate_iou(preds, masks)
                iou_scores.append(iou)
                
                val_bar.set_postfix(loss=loss.item(), iou=iou)
        
        epoch_val_loss = val_loss / len(val_loader.dataset)
        epoch_val_iou = np.mean(iou_scores)
        val_losses.append(epoch_val_loss)
        val_iou_scores.append(epoch_val_iou)
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Val IoU: {epoch_val_iou:.4f}')
        
        # 使用IoU进行早停判断
        early_stopping(epoch_val_iou, model)
        if early_stopping.early_stop:
            print("早停触发!")
            break
    
    model.load_state_dict(torch.load('/kaggle/working/best_model.pth'))
    
    return model, {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_iou_scores': val_iou_scores
    }

# 计算IoU
def calculate_iou(preds, targets):
    smooth = 1e-6
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    return iou.item()

# 计算Dice系数
def calculate_dice(preds, targets):
    smooth = 1e-6
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    dice = (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)
    return dice.item()

# 可视化训练历史
def plot_training_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['val_losses'], label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history['val_iou_scores'], label='Validation IoU', color='green')
    ax2.set_title('Validation IoU Score')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('IoU')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('/kaggle/working/training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

# 可视化预测结果
def visualize_predictions(model, test_loader, num_samples=5):
    model.eval()
    samples = []
    
    all_indices = list(range(len(test_loader.dataset)))
    selected_indices = random.sample(all_indices, num_samples)
    
    with torch.no_grad():
        for idx in selected_indices:
            image, mask, img_name = test_loader.dataset[idx]
            image_tensor = image.unsqueeze(0).to(device)
            
            prediction = model(image_tensor)
            prediction_binary = (prediction > 0.5).float()
            
            samples.append({
                'name': img_name,
                'image': image,
                'true_mask': mask.squeeze(),
                'pred_mask': prediction_binary.squeeze().cpu()
            })
    
    fig, axes = plt.subplots(num_samples, 4, figsize=(20, 5*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, sample in enumerate(samples):
        image = sample['image'].permute(1, 2, 0).numpy()
        image = (image * 0.5 + 0.5)
        true_mask = sample['true_mask'].numpy()
        pred_mask = sample['pred_mask'].numpy()
        
        difference = np.abs(true_mask - pred_mask)
        
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"原始图像: {sample['name']}")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(true_mask, cmap='gray')
        axes[i, 1].set_title("True")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_mask, cmap='gray')
        axes[i, 2].set_title("Predict")
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(image, alpha=0.6)
        axes[i, 3].imshow(difference, cmap='Reds', alpha=0.5)
        axes[i, 3].set_title("Difference(Red)")
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig('/kaggle/working/prediction_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return samples

# 在测试集上评估模型
def evaluate_model(model, test_loader):
    model.eval()
    total_iou = 0.0
    total_dice = 0.0
    total_samples = 0
    
    test_bar = tqdm(test_loader, desc='Testing')
    
    with torch.no_grad():
        for images, masks, _ in test_bar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = (outputs > 0.5).float()
            
            batch_iou = calculate_iou(preds, masks)
            total_iou += batch_iou * images.size(0)
            
            batch_dice = calculate_dice(preds, masks)
            total_dice += batch_dice * images.size(0)
            
            total_samples += images.size(0)
            
            test_bar.set_postfix(iou=batch_iou, dice=batch_dice)
    
    mean_iou = total_iou / total_samples
    mean_dice = total_dice / total_samples
    
    print(f"测试集评估结果:")
    print(f"平均IoU: {mean_iou:.4f}")
    print(f"平均Dice系数: {mean_dice:.4f}")
    
    return mean_iou, mean_dice

# 主函数
def main():
    # 超参数设置
    batch_size = 2  # 根据GPU内存调整
    learning_rate = 5e-5
    num_epochs = 100
    img_size = 512
    
    # 创建数据集和数据加载器
    train_dataset = FIVESDataset(train_image_dir, train_mask_dir, img_size=img_size)
    test_dataset = FIVESDataset(test_image_dir, test_mask_dir, img_size=img_size)
    
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(train_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    print(f"训练样本数: {len(train_subset)}")
    print(f"验证样本数: {len(val_subset)}")
    print(f"测试样本数: {len(test_dataset)}")
    
    # 初始化TransUNet模型 - 使用完全匹配的通道参数
    model = TransUNet(
        img_size=img_size,
        patch_size=16,
        in_channels=3,
        out_channels=1,
        embed_dim=512,  # 与最高级特征通道数匹配
        num_heads=8,
        mlp_dim=2048,
        num_layers=6
    ).to(device)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数总数: {total_params:,}")
    
    # 定义损失函数和优化器
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    
    # 训练模型
    print("开始训练TransUNet模型...")
    model, history = train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs)
    
    # 绘制训练历史
    plot_training_history(history)
    
    # 在测试集上评估模型
    print("在测试集上评估模型...")
    mean_iou, mean_dice = evaluate_model(model, test_loader)
    
    # 可视化预测结果
    print("可视化预测结果...")
    visualize_predictions(model, test_loader, num_samples=5)
    
    # 保存最终模型
    torch.save(model.state_dict(), '/kaggle/working/transunet_vessel_segmentation.pth')
    print("模型已保存为 '/kaggle/working/transunet_vessel_segmentation.pth'")

if __name__ == "__main__":
    main()